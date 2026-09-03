"""Capability-driven execution for compiled grouped JSON queries."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch

from src.runtime.aggregate_policy import direct_aggregate_enabled, query_chunk_rows
from src.runtime.domain_aggregate import (
    DomainAggregateNotApplicable,
    encoded_bounds,
    encoded_equals,
    encoded_isin,
    encoded_physical_codes,
    encoded_physical_values,
    encoded_slice,
    group_count_by_domain,
    group_count_distinct_by_encoded_domain,
    group_count_distinct_by_sparse_pairs,
    group_minmax_by_encoded_domain,
    group_minmax_by_sparse_keys,
    take_encoded_group_labels,
)
from src.runtime.result_labels import (
    labels_from_char_codes,
    make_label_column,
    variant_single_char_subcolumn,
)
from src.storage import Column, Table
from src.storage.columns.array_column import ArrayColumn
from src.storage.columns.column import CharColumn
from src.storage.datatype import DataType
from src.storage.columns.json_column import JsonColumn
from src.storage.columns.variant_column import VariantColumn
from src.utils.init_profiler import add_counter

from src.compile.ir import (
    AggregateRef,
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
    PhysicalQueryPlan,
    Projection,
    ScalarFunction,
)


class JsonPlanExecutionError(RuntimeError):
    """Raised when a compiled plan cannot execute on its physical columns."""


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _dtype_label(column) -> str:
    if isinstance(column, CharColumn):
        return "string"
    if isinstance(column, ArrayColumn):
        return "array"
    if isinstance(column, JsonColumn):
        return "object"
    if getattr(column, "dtype", None) == getattr(DataType, "object", None):
        return "object"
    if isinstance(column, VariantColumn):
        return "variant"
    dtype = getattr(column, "dtype", None)
    if dtype == DataType.int:
        return "int"
    if dtype == DataType.float:
        return "float"
    if hasattr(DataType, "bool") and dtype == DataType.bool:
        return "bool"
    return str(dtype)


def _arithmetic_value(operator, left, right):
    operations = {
        "add": torch.add,
        "sub": torch.sub,
        "mul": torch.mul,
        "div": torch.true_divide,
        "mod": torch.remainder,
    }
    try:
        return operations[operator](left, right)
    except KeyError as exc:
        raise JsonPlanExecutionError(
            f"unsupported arithmetic operator {operator!r}"
        ) from exc


def _scalar_value(function, operands):
    if function == "floor" and len(operands) == 1:
        value = operands[0]
        return torch.floor(value) if isinstance(value, torch.Tensor) else value // 1
    raise JsonPlanExecutionError(f"unsupported scalar function {function!r}")


class _Runtime:
    def __init__(self, table: Table, compact: bool):
        self.table = table
        self.compact = compact
        self.columns: Dict[PathRef, object] = {}
        self.codes: Dict[PathRef, object] = {}
        self.values: Dict[PathRef, object] = {}
        self._slice_bounds: Optional[Tuple[int, int]] = None
        self._slice_values: Dict[LogicalExpression, torch.Tensor] = {}

    def begin_slice(self, start: int, end: int) -> None:
        bounds = (start, end)
        if bounds != self._slice_bounds:
            self._slice_bounds = bounds
            self._slice_values.clear()

    def _cached_slice(self, expression, build):
        value = self._slice_values.get(expression)
        if value is None:
            value = build()
            self._slice_values[expression] = value
        return value

    def column(self, path: PathRef):
        if path not in self.columns:
            root = self.table.get_column_by_id(path.column)
            if not path.path:
                self.columns[path] = root
                return root
            try:
                column = root.get_subcolumn_by_path(path.dotted_path)
            except AttributeError as exc:
                raise JsonPlanExecutionError(
                    f"{path.column} is not a structured column"
                ) from exc
            self.columns[path] = column
        return self.columns[path]

    def physical_codes(self, path: PathRef):
        if path not in self.codes:
            column = self.column(path)
            physical = getattr(column, "get_physical_codes_for_groupby", None)
            eager = getattr(column, "get_data_for_groupby", None)
            if self.compact and physical is not None:
                values = physical()
            elif eager is not None:
                values = eager()
            else:
                values = column.data
            self.codes[path] = values
        return self.codes[path]

    def physical_values(self, path: PathRef):
        if path not in self.values:
            self.values[path] = encoded_physical_values(self.column(path))
        return self.values[path]

    def value_slice(self, expression: LogicalExpression, start: int, end: int):
        if isinstance(expression, Literal):
            return expression.value
        if isinstance(expression, PathRef):
            return self._cached_slice(
                expression,
                lambda: encoded_slice(self.physical_codes(expression), start, end),
            )
        if isinstance(expression, ArrayLength):
            if not isinstance(expression.value, PathRef):
                raise JsonPlanExecutionError("ARRAY_LENGTH requires a path")
            column = self.column(expression.value)
            if not isinstance(column, ArrayColumn):
                raise JsonPlanExecutionError(
                    f"{expression.value.qualified_name} is not an array"
                )
            return self._cached_slice(
                expression,
                lambda: column.get_array_lengths_slice(start, end),
            )
        if isinstance(expression, JsonType):
            if not isinstance(expression.value, PathRef):
                raise JsonPlanExecutionError("JSON_TYPE requires a path")
            column = self.column(expression.value)
            return self._cached_slice(
                expression,
                lambda: (
                    column.data[start:end]
                    if isinstance(column, VariantColumn)
                    else torch.zeros(
                        end - start,
                        dtype=torch.int8,
                        device=self.table.device,
                    )
                ),
            )
        if isinstance(expression, DatePart):
            if expression.part != "hour":
                raise JsonPlanExecutionError(
                    f"unsupported date part {expression.part!r}"
                )
            values = self.value_slice(expression.value, start, end).to(torch.int64)
            return self._cached_slice(
                expression,
                lambda: ((values // 1_000_000) % 86_400) // 3_600,
            )
        if isinstance(expression, ArithmeticExpression):
            left = self.value_slice(expression.left, start, end)
            right = self.value_slice(expression.right, start, end)
            return _arithmetic_value(expression.operator, left, right)
        if isinstance(expression, ScalarFunction):
            values = tuple(
                self.value_slice(item, start, end) for item in expression.operands
            )
            return _scalar_value(expression.function, values)
        if isinstance(expression, (
            BinaryPredicate,
            BooleanExpression,
            InPredicate,
            ArrayContains,
            ArrayDescendantContains,
        )):
            return self.predicate_slice(expression, start, end)
        raise JsonPlanExecutionError(f"unsupported runtime expression {expression!r}")

    def _path_equals(self, path: PathRef, value, start: int, end: int):
        column = self.column(path)
        if isinstance(column, VariantColumn):
            return (
                column.equals_literal_slice(start, end, value)
                if self.compact
                else column.eq(value)[start:end]
            )
        if self.compact:
            return encoded_equals(
                column, self.physical_codes(path), start, end, value
            )
        return column.eq(value)[start:end]

    def _null_slice(self, path: PathRef, start: int, end: int):
        column = self.column(path)
        if isinstance(column, VariantColumn):
            return column.data[start:end] < 0
        isnull = getattr(column, "isnull", None)
        if isnull is None:
            return torch.zeros(
                end - start, dtype=torch.bool, device=self.table.device
            )
        return isnull[start:end]

    def _validity_slice(self, expression, start: int, end: int):
        if isinstance(expression, Literal):
            return torch.full(
                (end - start,),
                expression.value is not None,
                dtype=torch.bool,
                device=self.table.device,
            )
        if isinstance(expression, PathRef):
            return ~self._null_slice(expression, start, end)
        if isinstance(expression, (ArrayLength, JsonType, DatePart)):
            if not isinstance(expression.value, PathRef):
                raise JsonPlanExecutionError(
                    f"{type(expression).__name__} requires a path"
                )
            return ~self._null_slice(expression.value, start, end)
        if isinstance(expression, ArithmeticExpression):
            return (
                self._validity_slice(expression.left, start, end)
                & self._validity_slice(expression.right, start, end)
            )
        if isinstance(expression, ScalarFunction):
            result = torch.ones(
                end - start, dtype=torch.bool, device=self.table.device
            )
            for operand in expression.operands:
                result &= self._validity_slice(operand, start, end)
            return result
        return torch.ones(
            end - start, dtype=torch.bool, device=self.table.device
        )

    def _column_equals_slice(self, column, value, start: int, end: int):
        if isinstance(column, VariantColumn):
            return (
                column.equals_literal_slice(start, end, value)
                if self.compact
                else column.eq(value)[start:end]
            )
        if isinstance(column, CharColumn):
            codes = (
                encoded_physical_codes(column)
                if self.compact
                else column.get_data_for_groupby()
            )
            return encoded_equals(column, codes, start, end, value)
        data = getattr(column, "data", None)
        decoder = getattr(data, "decode_slice", None)
        values = (
            decoder(start, end)
            if decoder is not None
            else data[start:end]
        )
        return values == value

    @staticmethod
    def _reduce_array_exists(matches, offsets, child_start, isnull=None):
        relative = (offsets - child_start).to(torch.long)
        prefix = torch.empty(
            matches.numel() + 1, dtype=torch.int32, device=matches.device
        )
        prefix[0] = 0
        prefix[1:] = matches.to(torch.int32).cumsum(0)
        result = (prefix[relative[1:]] - prefix[relative[:-1]]) > 0
        if isnull is not None:
            result &= ~isnull
        return result

    def _array_descendant_slice(
        self, expression: ArrayDescendantContains, start: int, end: int
    ):
        if not isinstance(expression.array, PathRef):
            raise JsonPlanExecutionError(
                "ARRAY_DESCENDANT_CONTAINS requires an array path"
            )
        if not isinstance(expression.value, Literal):
            raise JsonPlanExecutionError(
                "ARRAY_DESCENDANT_CONTAINS requires a literal value"
            )
        root = self.column(expression.array)
        if not isinstance(root, ArrayColumn):
            raise JsonPlanExecutionError(
                f"{expression.array.qualified_name} is not an array"
            )

        root_offsets = root.row_offsets[start:end + 1]
        child_start = int(root_offsets[0].item())
        child_end = int(root_offsets[-1].item())
        layers = [(
            root_offsets,
            child_start,
            None if root.isnull is None else root.isnull[start:end],
        )]
        current = root.elements
        current_start, current_end = child_start, child_end

        for index, segment in enumerate(expression.descendant_path):
            if not isinstance(current, JsonColumn):
                raise JsonPlanExecutionError(
                    f"array descendant {segment!r} does not follow an object"
                )
            try:
                column = current.get_subcolumn_by_path(segment)
            except KeyError as exc:
                raise JsonPlanExecutionError(
                    f"array descendant path not found: {segment}"
                ) from exc
            terminal = index == len(expression.descendant_path) - 1
            if terminal:
                matches = self._column_equals_slice(
                    column,
                    expression.value.value,
                    current_start,
                    current_end,
                )
                break
            if not isinstance(column, ArrayColumn):
                raise JsonPlanExecutionError(
                    f"non-terminal array descendant {segment!r} is not an array"
                )
            offsets = column.row_offsets[current_start:current_end + 1]
            next_start = int(offsets[0].item())
            next_end = int(offsets[-1].item())
            layers.append((
                offsets,
                next_start,
                None if column.isnull is None else column.isnull[current_start:current_end],
            ))
            current = column.elements
            current_start, current_end = next_start, next_end
        else:
            raise JsonPlanExecutionError("array descendant path cannot be empty")

        for offsets, layer_start, isnull in reversed(layers):
            matches = self._reduce_array_exists(
                matches, offsets, layer_start, isnull=isnull
            )
        return matches

    def predicate_slice(
        self,
        expression: LogicalExpression,
        start: int,
        end: int,
        candidate: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(expression, InPredicate):
            if isinstance(expression.value, PathRef) and all(
                isinstance(option, Literal) for option in expression.options
            ):
                path = expression.value
                column = self.column(path)
                values = tuple(option.value for option in expression.options)
                if self.compact:
                    result = encoded_isin(
                        column, self.physical_codes(path), start, end, values
                    )
                else:
                    row_index = torch.arange(
                        start, end, dtype=torch.int64, device=self.table.device
                    )
                    result = column.apply_index(row_index).isin(values)
            else:
                value = self.value_slice(expression.value, start, end)
                options = torch.as_tensor(
                    [option.value for option in expression.options],
                    device=self.table.device,
                )
                result = torch.isin(value, options)
            result &= self._validity_slice(expression.value, start, end)
            return result if candidate is None else result & candidate

        if isinstance(expression, ArrayContains):
            if not isinstance(expression.array, PathRef) or not isinstance(expression.value, Literal):
                raise JsonPlanExecutionError(
                    "ARRAY_CONTAINS requires a path and a literal"
                )
            column = self.column(expression.array)
            if not isinstance(column, ArrayColumn):
                raise JsonPlanExecutionError(
                    f"{expression.array.qualified_name} is not an array"
                )
            result = column.contains_slice(
                expression.value.value,
                start,
                end,
                candidate_mask=candidate,
            )
            return result if candidate is None else result & candidate

        if isinstance(expression, ArrayDescendantContains):
            result = self._array_descendant_slice(expression, start, end)
            return result if candidate is None else result & candidate

        if isinstance(expression, BooleanExpression):
            if expression.operator == "not":
                result = ~self.predicate_slice(expression.operands[0], start, end)
                return result if candidate is None else result & candidate
            if expression.operator == "and":
                result = candidate
                for operand in expression.operands:
                    result = self.predicate_slice(
                        operand, start, end, candidate=result
                    )
                return result
            if expression.operator == "or":
                left = self.predicate_slice(expression.operands[0], start, end)
                right = self.predicate_slice(expression.operands[1], start, end)
                result = left | right
                return result if candidate is None else result & candidate
            raise JsonPlanExecutionError(
                f"unsupported boolean operator {expression.operator}"
            )

        if not isinstance(expression, BinaryPredicate):
            raise JsonPlanExecutionError(
                f"expression is not a predicate: {expression!r}"
            )

        if expression.operator in {"is_null", "is_not_null"}:
            if not isinstance(expression.left, PathRef):
                raise JsonPlanExecutionError("IS NULL requires a path")
            result = self._null_slice(expression.left, start, end)
            if expression.operator == "is_not_null":
                result = ~result
        elif (
            isinstance(expression.left, JsonType)
            and isinstance(expression.left.value, PathRef)
            and isinstance(expression.right, Literal)
            and isinstance(expression.right.value, str)
            and expression.operator in {"eq", "ne"}
        ):
            column = self.column(expression.left.value)
            expected = expression.right.value.lower()
            if isinstance(column, VariantColumn):
                type_id = next(
                    (
                        subtype_id
                        for subtype_id, subtype in column.sub_columns.items()
                        if _dtype_label(subtype).lower() == expected
                    ),
                    None,
                )
                result = (
                    torch.zeros(end - start, dtype=torch.bool, device=self.table.device)
                    if type_id is None
                    else column.data[start:end] == type_id
                )
            else:
                matches_type = _dtype_label(column).lower() == expected
                result = torch.full(
                    (end - start,),
                    matches_type,
                    dtype=torch.bool,
                    device=self.table.device,
                )
                isnull = getattr(column, "isnull", None)
                if isnull is not None:
                    result &= ~isnull[start:end]
            if expression.operator == "ne":
                result = ~result
                result &= ~self._null_slice(
                    expression.left.value, start, end
                )
        elif (
            isinstance(expression.left, PathRef)
            and isinstance(expression.right, Literal)
            and expression.operator in {"eq", "ne"}
        ):
            result = self._path_equals(
                expression.left, expression.right.value, start, end
            )
            if expression.operator == "ne":
                result = ~result
                result &= ~self._null_slice(expression.left, start, end)
        else:
            left = self.value_slice(expression.left, start, end)
            right = self.value_slice(expression.right, start, end)
            operations = {
                "eq": torch.eq,
                "ne": torch.ne,
                "gt": torch.gt,
                "ge": torch.ge,
                "lt": torch.lt,
                "le": torch.le,
            }
            try:
                operation = operations[expression.operator]
            except KeyError as exc:
                raise JsonPlanExecutionError(
                    f"unsupported comparison {expression.operator}"
                ) from exc
            result = operation(left, right)
            result &= self._validity_slice(expression.left, start, end)
            result &= self._validity_slice(expression.right, start, end)
        return result if candidate is None else result & candidate


@dataclass
class _BoundGroupKey:
    projection: Projection
    domain: Optional[int]
    normalized_slice: Callable[[int, int], torch.Tensor]
    materialize: Callable[[torch.Tensor], object]
    source: object = None
    physical_offset: Optional[int] = None


def _bind_group_key(runtime: _Runtime, projection: Projection) -> _BoundGroupKey:
    expression = projection.expression
    device = runtime.table.device

    if isinstance(expression, PathRef):
        column = runtime.column(expression)
        codes = runtime.physical_codes(expression)
        minimum, maximum = encoded_bounds(column, codes)
        domain = maximum - minimum + 1

        def normalized(start, end):
            return encoded_slice(codes, start, end) - minimum

        label_source = variant_single_char_subcolumn(column)
        if isinstance(column, CharColumn) and (
            getattr(column, "_display_values", None) is None
        ):
            def materialize(values):
                raw = values.to(torch.int64) + minimum
                return take_encoded_group_labels(column, raw)
        elif label_source is not None:
            def materialize(values):
                raw = values.to(torch.int64) + minimum
                if getattr(label_source, "_display_values", None) is None:
                    return take_encoded_group_labels(label_source, raw)
                return make_label_column(
                    labels_from_char_codes(label_source, raw), device=device
                )
        else:
            def materialize(values):
                raw = values.to(torch.int64) + minimum
                return Column(
                    raw,
                    dtype=getattr(column, "dtype", DataType.int),
                    device=device,
                )
        return _BoundGroupKey(
            projection,
            domain,
            normalized,
            materialize,
            source=codes,
            physical_offset=minimum,
        )

    if isinstance(expression, JsonType):
        if not isinstance(expression.value, PathRef):
            raise JsonPlanExecutionError("JSON_TYPE requires a path")
        column = runtime.column(expression.value)
        if isinstance(column, VariantColumn):
            domain = max(column.sub_columns, default=-1) + 1

            def normalized(start, end):
                return column.data[start:end].to(torch.int64)

            def materialize(values):
                labels = [
                    _dtype_label(column.sub_columns.get(int(type_id)))
                    for type_id in values.detach().cpu().tolist()
                ]
                return make_label_column(labels, device=device)
        else:
            domain = 1
            label = _dtype_label(column)

            def normalized(start, end):
                return torch.zeros(
                    end - start,
                    dtype=torch.int64,
                    device=device,
                )

            def materialize(values):
                return make_label_column(
                    [label] * int(values.numel()), device=device
                )

        return _BoundGroupKey(
            projection, domain, normalized, materialize,
            source=getattr(column, "data", None),
        )

    if isinstance(expression, DatePart):
        if expression.part != "hour":
            raise JsonPlanExecutionError(
                f"unsupported date part {expression.part!r}"
            )

        def normalized(start, end):
            return runtime.value_slice(expression, start, end).to(torch.int64)

        def materialize(values):
            return Column(values.to(torch.int64), dtype=DataType.int, device=device)

        source = (
            runtime.physical_values(expression.value)
            if isinstance(expression.value, PathRef)
            else None
        )
        return _BoundGroupKey(
            projection, 24, normalized, materialize, source=source
        )

    if isinstance(expression, ArrayLength):
        def normalized(start, end):
            return runtime.value_slice(expression, start, end).to(torch.int64)

        def materialize(values):
            return Column(values.to(torch.int64), dtype=DataType.int, device=device)

        return _BoundGroupKey(projection, None, normalized, materialize)

    if isinstance(expression, (
        BinaryPredicate,
        BooleanExpression,
        InPredicate,
        ArrayContains,
        ArrayDescendantContains,
    )):
        def normalized(start, end):
            return runtime.predicate_slice(expression, start, end).to(torch.int64)

        def materialize(values):
            return Column(values.to(torch.int64), dtype=DataType.int, device=device)

        return _BoundGroupKey(projection, 2, normalized, materialize)

    raise JsonPlanExecutionError(
        f"unsupported grouping expression {projection.expression!r}"
    )


def _fused_key_source(runtime: _Runtime, plan: PhysicalQueryPlan, keys):
    for key in keys[1:]:
        if key.domain is None:
            raise JsonPlanExecutionError(
                "only the leading group key may have an unbounded domain"
            )

    key_domain = 1
    for key in keys:
        if key.domain is None:
            key_domain = None
            break
        key_domain *= int(key.domain)
    if key_domain is None:
        fused_dtype = torch.int64
    elif key_domain <= 1 << 8:
        fused_dtype = torch.uint8
    elif key_domain <= 1 << 15:
        fused_dtype = torch.int16
    elif key_domain <= 1 << 31:
        fused_dtype = torch.int32
    else:
        fused_dtype = torch.int64

    def selected_key_slice(start: int, end: int):
        runtime.begin_slice(start, end)
        selected = (
            runtime.predicate_slice(plan.where, start, end)
            if plan.where is not None
            else None
        )
        fused = keys[0].normalized_slice(start, end).to(fused_dtype)
        for key in keys[1:]:
            fused = fused * int(key.domain) + key.normalized_slice(
                start, end
            ).to(fused_dtype)
        return fused if selected is None else fused[selected]

    return selected_key_slice, key_domain


def _split_fused_keys(fused: torch.Tensor, keys) -> Tuple[torch.Tensor, ...]:
    components = [None] * len(keys)
    remainder = fused.to(torch.int64)
    for index in range(len(keys) - 1, 0, -1):
        domain = int(keys[index].domain)
        components[index] = remainder % domain
        remainder = torch.div(remainder, domain, rounding_mode="floor")
    components[0] = remainder
    return tuple(components)


def _selected_rows(runtime: _Runtime, plan: PhysicalQueryPlan, start: int, end: int):
    runtime.begin_slice(start, end)
    if plan.where is None:
        return torch.ones(
            end - start, dtype=torch.bool, device=runtime.table.device
        )
    return runtime.predicate_slice(plan.where, start, end)


def _record_aggregate_execution(kind: str, *, dense: bool, row_count: int,
                                fused_key_value: bool = False) -> None:
    mode = "dense" if dense else "sparse"
    add_counter(f"json_aggregate_{kind}_{mode}_executions", 1)
    chunk_rows = query_chunk_rows(row_count)
    chunks = (row_count + chunk_rows - 1) // chunk_rows if row_count else 0
    add_counter("json_aggregate_input_chunks", chunks)
    if fused_key_value:
        add_counter("json_aggregate_fused_key_value_executions", 1)


def _execute_count(runtime, plan, keys):
    selected_key_source, key_domain = _fused_key_source(runtime, plan, keys)
    dense = key_domain is not None
    try:
        grouped = group_count_by_domain(
            runtime.table.length,
            None,
            None,
            selected_key_source=selected_key_source,
            key_domain=key_domain,
            device=runtime.table.device,
        )
    except DomainAggregateNotApplicable:
        dense = False
        grouped = group_count_by_domain(
            runtime.table.length,
            None,
            None,
            selected_key_source=selected_key_source,
            key_domain=None,
            device=runtime.table.device,
        )
    _record_aggregate_execution(
        "count", dense=dense, row_count=runtime.table.length)
    components = _split_fused_keys(grouped.keys, keys)
    values = {
        aggregate.alias: grouped.counts
        for aggregate in plan.aggregates
        if aggregate.function == "count_star"
    }
    return components, values, grouped.selected_rows


def _execute_count_distinct(runtime, plan, keys):
    if len(keys) != 1 or keys[0].domain is None or keys[0].source is None:
        raise JsonPlanExecutionError(
            "COUNT DISTINCT currently requires one bounded physical group key"
        )
    distinct_specs = [
        item for item in plan.aggregates
        if item.function == "count_distinct"
    ]
    if len(distinct_specs) != 1 or not isinstance(
        distinct_specs[0].expression, PathRef
    ):
        raise JsonPlanExecutionError(
            "COUNT DISTINCT currently requires one physical path"
        )
    spec = distinct_specs[0]
    path = spec.expression
    column = runtime.column(path)
    codes = runtime.physical_codes(path)
    minimum, maximum = encoded_bounds(column, codes)
    domain = maximum - minimum + 1

    def selector(start, end):
        return _selected_rows(runtime, plan, start, end)

    def selected_pair(start, end):
        selected = selector(start, end)
        groups = keys[0].normalized_slice(start, end)
        distinct = encoded_slice(codes, start, end) - minimum
        valid = runtime._validity_slice(path, start, end)
        return (
            groups[selected].to(torch.int64),
            distinct[selected].to(torch.int64),
            valid[selected],
        )

    dense = True
    fused_key_value = keys[0].physical_offset is None
    try:
        if keys[0].physical_offset is None:
            grouped = group_count_distinct_by_encoded_domain(
                keys[0].source,
                codes,
                None,
                selected_pair_source=selected_pair,
                group_domain=int(keys[0].domain),
                distinct_domain=domain,
                group_offset=0,
                distinct_offset=0,
            )
            grouped_keys = grouped.keys
        else:
            group_offset = int(keys[0].physical_offset)
            grouped = group_count_distinct_by_encoded_domain(
                keys[0].source,
                codes,
                selector,
                group_domain=int(keys[0].domain),
                distinct_domain=domain,
                group_offset=group_offset,
                distinct_offset=minimum,
                group_raw_min_max=(
                    group_offset,
                    group_offset + int(keys[0].domain) - 1,
                ),
                distinct_raw_min_max=(minimum, maximum),
                distinct_isnull=getattr(column, "isnull", None),
            )
            grouped_keys = grouped.keys - group_offset
    except DomainAggregateNotApplicable:
        dense = False
        grouped = group_count_distinct_by_sparse_pairs(
            runtime.table.length,
            selected_pair,
            group_domain=int(keys[0].domain),
            distinct_domain=domain,
        )
        grouped_keys = grouped.keys
    _record_aggregate_execution(
        "count_distinct",
        dense=dense,
        row_count=runtime.table.length,
        fused_key_value=fused_key_value,
    )
    values = {}
    for aggregate in plan.aggregates:
        if aggregate.function == "count_star":
            values[aggregate.alias] = grouped.counts
        elif aggregate.function == "count_distinct":
            values[aggregate.alias] = grouped.distinct_counts
    return (grouped_keys,), values, grouped.selected_rows


def _execute_minmax(runtime, plan, keys):
    if len(keys) != 1 or keys[0].domain is None or keys[0].source is None:
        raise JsonPlanExecutionError(
            "MIN/MAX currently requires one bounded physical group key"
        )
    specs = tuple(plan.aggregates)
    expressions = {item.expression for item in specs}
    if len(expressions) != 1:
        raise JsonPlanExecutionError(
            "one MIN/MAX execution pass requires a shared input expression"
        )
    expression = next(iter(expressions))
    if not isinstance(expression, PathRef):
        raise JsonPlanExecutionError("MIN/MAX currently requires a physical path")
    value_column = runtime.column(expression)
    source = runtime.physical_values(expression)
    value_isnull = getattr(value_column, "isnull", None)

    def selector(start, end):
        selected = _selected_rows(runtime, plan, start, end)
        if value_isnull is not None:
            selected &= ~value_isnull[start:end]
        return selected

    def selected_pair(start, end):
        selected = selector(start, end)
        groups = keys[0].normalized_slice(start, end)
        values = encoded_slice(source, start, end)
        return groups[selected].to(torch.int64), values[selected].to(torch.int64)

    dense = True
    fused_key_value = keys[0].physical_offset is None
    try:
        if keys[0].physical_offset is None:
            grouped = group_minmax_by_encoded_domain(
                keys[0].source,
                source,
                None,
                selected_pair_source=selected_pair,
                group_domain=int(keys[0].domain),
                group_offset=0,
                need_min=any(item.function == "min" for item in specs),
                need_max=any(item.function == "max" for item in specs),
            )
            grouped_keys = grouped.keys
        else:
            group_offset = int(keys[0].physical_offset)
            grouped = group_minmax_by_encoded_domain(
                keys[0].source,
                source,
                selector,
                group_domain=int(keys[0].domain),
                group_offset=group_offset,
                raw_min_max=(
                    group_offset,
                    group_offset + int(keys[0].domain) - 1,
                ),
                need_min=any(item.function == "min" for item in specs),
                need_max=any(item.function == "max" for item in specs),
            )
            grouped_keys = grouped.keys - group_offset
    except DomainAggregateNotApplicable:
        dense = False
        grouped = group_minmax_by_sparse_keys(
            runtime.table.length,
            selected_pair,
        )
        grouped_keys = grouped.keys
    _record_aggregate_execution(
        "minmax",
        dense=dense,
        row_count=runtime.table.length,
        fused_key_value=fused_key_value,
    )
    values = {}
    for aggregate in specs:
        if aggregate.function == "min":
            values[aggregate.alias] = grouped.minimums
        elif aggregate.function == "max":
            values[aggregate.alias] = grouped.maximums
    return (grouped_keys,), values, grouped.selected_rows


def _execute_aggregates(runtime, plan, keys):
    functions = {item.function for item in plan.aggregates}
    if functions == {"count_star"}:
        return _execute_count(runtime, plan, keys)
    if functions <= {"count_star", "count_distinct"} and "count_distinct" in functions:
        return _execute_count_distinct(runtime, plan, keys)
    if functions <= {"min", "max"}:
        return _execute_minmax(runtime, plan, keys)
    raise JsonPlanExecutionError(
        f"unsupported aggregate combination: {sorted(functions)}"
    )


def _result_value(expression, aggregate_values):
    if isinstance(expression, AggregateRef):
        try:
            return aggregate_values[expression.alias]
        except KeyError as exc:
            raise JsonPlanExecutionError(
                f"aggregate result {expression.alias!r} is unavailable"
            ) from exc
    if isinstance(expression, Literal):
        return expression.value
    if isinstance(expression, ArithmeticExpression):
        return _arithmetic_value(
            expression.operator,
            _result_value(expression.left, aggregate_values),
            _result_value(expression.right, aggregate_values),
        )
    if isinstance(expression, ScalarFunction):
        if (
            expression.function == "floor"
            and len(expression.operands) == 1
            and isinstance(expression.operands[0], ArithmeticExpression)
            and expression.operands[0].operator == "div"
        ):
            division = expression.operands[0]
            left = _result_value(division.left, aggregate_values)
            right = _result_value(division.right, aggregate_values)
            if isinstance(left, torch.Tensor) and not left.dtype.is_floating_point:
                return torch.div(left, right, rounding_mode="floor")
        return _scalar_value(
            expression.function,
            tuple(
                _result_value(item, aggregate_values)
                for item in expression.operands
            ),
        )
    raise JsonPlanExecutionError(
        f"expression is not valid after aggregation: {expression!r}"
    )


def _result_alias_values(plan, keys, components, aggregate_values):
    values = {
        key.projection.alias: component
        for key, component in zip(keys, components)
    }
    for projection in plan.result_projections:
        if projection.alias in values:
            continue
        values[projection.alias] = _result_value(
            projection.expression, aggregate_values
        )
    return values


def _take_result_rows(components, aggregate_values, index):
    return (
        tuple(item.index_select(0, index) for item in components),
        {
            alias: value.index_select(0, index)
            for alias, value in aggregate_values.items()
        },
    )


def _early_topk(plan, keys, components, aggregate_values):
    if plan.limit is None or len(plan.order_by) != 1:
        return components, aggregate_values, False
    aliases = _result_alias_values(plan, keys, components, aggregate_values)
    order = plan.order_by[0]
    value = aliases.get(order.alias)
    if not isinstance(value, torch.Tensor) or value.dim() != 1:
        return components, aggregate_values, False
    limit = min(plan.limit, int(value.numel()))
    if limit == 0:
        index = torch.empty(
            0, dtype=torch.int64, device=runtime_device(value)
        )
    else:
        index = torch.topk(
            value,
            k=limit,
            largest=order.descending,
            sorted=True,
        ).indices
    components, aggregate_values = _take_result_rows(
        components, aggregate_values, index
    )
    return components, aggregate_values, True


def runtime_device(value):
    return value.device if isinstance(value, torch.Tensor) else "cpu"


def _tensor_column(value, *, length, device):
    if not isinstance(value, torch.Tensor):
        value = torch.full((length,), value, device=device)
    if value.dtype.is_floating_point:
        dtype = DataType.float
    else:
        dtype = DataType.int
    return Column(value, dtype=dtype, device=device)


def _materialize_result(plan, keys, components, aggregate_values, device):
    key_columns = {
        key.projection.alias: key.materialize(component)
        for key, component in zip(keys, components)
    }
    length = int(components[0].numel()) if components else 0
    names = []
    columns = []
    projections = plan.result_projections or tuple(plan.projections) + tuple(
        Projection(item.alias, AggregateRef(item.alias))
        for item in plan.aggregates
    )
    for projection in projections:
        names.append(projection.alias)
        if projection.alias in key_columns:
            columns.append(key_columns[projection.alias])
        else:
            columns.append(_tensor_column(
                _result_value(projection.expression, aggregate_values),
                length=length,
                device=device,
            ))
    return Table(names, columns, length=length, device=device)


def execute_json_plan(
    table: Table,
    plan: PhysicalQueryPlan,
    *,
    compact: Optional[bool] = None,
):
    """Execute a compiled grouped JSON plan without query-specific dispatch."""
    if not plan.group_by:
        raise JsonPlanExecutionError("the current executor requires GROUP BY")
    if not plan.aggregates:
        raise JsonPlanExecutionError("the current executor requires an aggregate")

    device = table.device
    stages = {}
    bind_started = time.time()
    compact = direct_aggregate_enabled() if compact is None else compact
    runtime = _Runtime(table, compact=compact)
    keys = tuple(_bind_group_key(runtime, item) for item in plan.group_by)
    _sync(device)
    stages["bind"] = time.time() - bind_started

    filter_started = time.time()
    try:
        components, aggregate_values, selected_rows = _execute_aggregates(
            runtime, plan, keys
        )
    except DomainAggregateNotApplicable as exc:
        raise JsonPlanExecutionError(str(exc)) from exc
    _sync(device)
    stages["filter"] = time.time() - filter_started

    aggregate_started = time.time()
    components, aggregate_values, early_ordered = _early_topk(
        plan, keys, components, aggregate_values
    )
    result = _materialize_result(
        plan, keys, components, aggregate_values, device
    )
    _sync(device)
    stages["agg"] = time.time() - aggregate_started

    sort_started = time.time()
    if plan.order_by and result.length > 1 and not early_ordered:
        result = result.order_by(
            [(item.alias, item.descending) for item in plan.order_by]
        )
    if plan.limit is not None and result.length > plan.limit and not early_ordered:
        index = torch.arange(plan.limit, device=device, dtype=torch.int64)
        result = result.apply_index(index)
    _sync(device)
    stages["sort"] = time.time() - sort_started
    return result, stages, selected_rows
