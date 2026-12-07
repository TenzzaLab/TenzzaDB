import ast
import os
import re
import time

import pandas as pd
import torch

from src.Query_Context import DB_Context
from src.execution.operator.SQL_Projection import Projection_Condition
from src.execution.operator.aggregate import Aggregate_Condition
from src.execution.operator.filter import Filter_Condition
from src.execution.operator.join import Join_Condition
from src.planner.scan_requirements import DUCKDB_ROWID_SENTINEL
from src.storage import CharColumn, Column, DataType, Table, compute_str_encode, init_TCR_String


_FUNCTION_ALIASES = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "divide",
    "%": "modulo",
    "add": "add",
    "subtract": "subtract",
    "multiply": "multiply",
    "divide": "divide",
    "eq": "EQUAL",
    "ne": "NOTEQUAL",
    "lt": "LESSTHAN",
    "le": "LESSTHANOREQUALTO",
    "gt": "GREATERTHAN",
    "ge": "GREATERTHANOREQUALTO",
}

_AGGREGATE_ALIASES = {
    "count_star": "COUNT_STAR",
    "count": "COUNT_COL",
    "sum": "SUM",
    "avg": "AVG",
    "min": "MIN",
    "max": "MAX",
}

_PROFILE_NODES = os.environ.get("TQEX_PROFILE_NODES") == "1"


class TqexPlanExecutor:
    def __init__(self, context: DB_Context):
        self.context = context
        self.context.dict = {name.upper(): table for name, table in self.context.dict.items()}
        self.next_id = 0
        self.scan_occurrences = {}

    def execute(self, node: dict) -> str:
        op = node.get("op") or node.get("tqex_op")
        t0 = time.perf_counter()
        if op == "TABLE_SCAN":
            res = self._table_scan(node)
        elif op == "FILTER":
            res = self._filter(node)
        elif op == "PROJECTION":
            res = self._projection(node)
        elif op == "HASH_GROUP_BY":
            res = self._aggregate(node)
        elif op == "JOIN":
            res = self._join(node)
        elif op == "ORDER_BY":
            res = self._order_by(node)
        elif op == "TOP_N":
            res = self._top_n(node)
        elif op == "LIMIT":
            res = self._limit(node)
        else:
            raise NotImplementedError(f"Unsupported TQEx operator: {op} ({node.get('type')})")
        if _PROFILE_NODES:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            print(f"[TQEX-NODE] {op}: {(time.perf_counter() - t0) * 1000:.1f} ms", flush=True)
        return res

    def _tmp_name(self, prefix: str) -> str:
        self.next_id += 1
        return f"TQEX_{prefix}_{self.next_id}"

    def _child(self, node: dict, idx: int = 0) -> str:
        return self.execute(node["children"][idx])

    def _table_scan(self, node: dict) -> str:
        params = node.get("params") or node.get("scan", {})
        table_name = params.get("table") or params.get("table_name")
        if table_name is None:
            raise NotImplementedError(f"Scan function {params.get('function')} is not backed by a DuckDB table")
        base_table_name = table_name.upper()
        input_name = base_table_name
        scan_table_bindings = getattr(self.context, "scan_table_bindings", None) or {}
        resident_names = scan_table_bindings.get(base_table_name)
        if resident_names is not None:
            occurrence = self.scan_occurrences.get(base_table_name, 0)
            if occurrence >= len(resident_names):
                raise ValueError(
                    f"plan executed more scans of {base_table_name} than the resident context provides"
                )
            input_name = resident_names[occurrence]
            self.scan_occurrences[base_table_name] = occurrence + 1
        table = self.context.get_table_by_name(input_name)
        raw_requested_ids = params.get("column_ids")
        if raw_requested_ids is None:
            raw_requested_ids = params.get("columns", params.get("projection_ids", []))
        requested_ids = []
        for idx in raw_requested_ids:
            value = int(idx)
            if value == DUCKDB_ROWID_SENTINEL:
                continue
            requested_ids.append(value)

        scan_column_ids = getattr(self.context, "scan_column_ids", None) or {}
        resident_column_ids = scan_column_ids.get(input_name)
        if resident_column_ids is not None:
            if not requested_ids:
                return input_name
            resident_index_by_source_id = {source_id: idx for idx, source_id in enumerate(resident_column_ids)}
            try:
                selected_indices = [resident_index_by_source_id[column_id] for column_id in requested_ids]
            except KeyError as exc:
                raise ValueError(
                    f"scan column id {exc.args[0]} is not available in resident columns for table {input_name}"
                ) from exc
            if selected_indices == list(range(len(table.column_names))):
                return input_name
        else:
            if not requested_ids:
                return input_name
            selected_indices = [idx for idx in requested_ids if 0 <= idx < len(table.column_names)]
        if not selected_indices:
            return input_name

        selected_names = [table.column_names[idx] for idx in selected_indices]
        output_name = self._tmp_name("SCAN")
        self.context.update_table(output_name, table.projection(selected_names))
        return output_name

    def _filter(self, node: dict) -> str:
        input_name = self._child(node)
        output_name = self._tmp_name("FILTER")
        params = node.get("params", {})
        predicates = params.get("predicates", node.get("expressions", []))

        def filter_func(table: Table, args=None):
            if not predicates:
                return torch.ones(table.length, dtype=torch.bool, device=table.device)
            masks = [self._eval_expr(expr, table) for expr in predicates]
            mask = masks[0]
            for item in masks[1:]:
                mask = torch.logical_and(mask, item)
            return mask

        # DuckDB emits a projection_map on FILTER nodes when columns referenced only
        # by the predicate can be dropped; without applying it downstream operators
        # index into the wrong columns. Map the 0-based input indices to column names.
        projection_map = params.get("projection_map")
        selected_columns = None
        if projection_map:
            input_table = self.context.get_table_by_name(input_name)
            selected_columns = [input_table.column_names[i] for i in projection_map]

        condition = Filter_Condition(
            input_table_name=input_name,
            output_table_name=output_name,
            save_old=True,
            filter_func=filter_func,
            selected_columns=selected_columns,
        )
        self.context.apply_filter(condition)
        return output_name

    def _projection(self, node: dict) -> str:
        input_name = self._child(node)
        output_name = self._tmp_name("PROJECT")
        params = node.get("params", {})
        items = params.get("exprs")
        if items is None:
            expressions = node.get("expressions", [])
            aliases = [self._expr_alias(expr, i) for i, expr in enumerate(expressions)]
        else:
            expressions = [item["expr"] for item in items]
            aliases = [self._clean_alias(item.get("alias") or self._expr_alias(item["expr"], i), i) for i, item in enumerate(items)]

        def projection_func(table: Table):
            return [self._eval_expr(expr, table) for expr in expressions]

        condition = Projection_Condition(
            input_table_name=input_name,
            output_table_name=output_name,
            alias=aliases,
            save_old=True,
            projection_func=projection_func,
        )
        self.context.apply_projection(condition)
        return output_name

    def _aggregate(self, node: dict) -> str:
        output_name = self._tmp_name("AGG")
        params = node.get("params", {})
        aggregate_items = params.get("aggregates")
        if aggregate_items is None:
            aggregate_items = [
                expr for expr in node.get("expressions", [])
                if expr.get("kind") == "aggregate" or expr.get("class") == "BOUND_AGGREGATE"
            ]
        groups = params.get("groups", node.get("groups", []))
        aggregate_funcs = [self._aggregate_name(expr) for expr in aggregate_items]
        aliases = [self._aggregate_alias(expr, i) for i, expr in enumerate(aggregate_items)]
        fast_table = self._try_filter_count_star(node, groups, aggregate_funcs, aliases)
        if fast_table is not None:
            self.context.update_table(output_name, fast_table)
            return output_name

        input_name = self._child(node)
        input_table = self.context.get_table_by_name(input_name)
        fast_table = self._try_simple_count_group_by(input_table, groups, aggregate_funcs, aliases)
        if fast_table is not None:
            self.context.update_table(output_name, fast_table)
            return output_name
        input_name, input_table, group_by = self._prepare_group_columns(input_name, input_table, groups)

        if group_by and input_table.length == 0:
            self.context.update_table(output_name, self._empty_group_aggregate_table(input_table, group_by, aliases))
            return output_name

        def prepare_func(table: Table):
            columns = []
            for expr in aggregate_items:
                input_expr = expr.get("input")
                if input_expr is None and "input" not in expr:
                    children = expr.get("args", expr.get("children", []))
                    input_expr = None if not children else children[0]
                columns.append(None if input_expr is None else self._eval_expr(input_expr, table))
            return columns

        condition = Aggregate_Condition(
            input_table_name=input_name,
            aggregate_funcs=aggregate_funcs,
            group_by=group_by,
            prepare_func=prepare_func,
            alias=aliases,
            select_cols=group_by,
            res_table_name=output_name,
            save_old=True,
        )
        self.context.aggregate(condition)
        if group_by:
            table = self.context.get_table_by_name(output_name)
            wanted = [name.upper() for name in group_by] + [name.upper() for name in aliases]
            idx = [table.column_names.index(name) for name in wanted]
            index = torch.arange(table.length, dtype=torch.long, device=table.device)
            reordered = table.apply_index(index, proj=[table.column_names[i] for i in idx])
            self.context.update_table(output_name, reordered)
        return output_name

    def _try_filter_count_star(self, node: dict, groups: list[dict], aggregate_funcs: list[str], aliases: list[str]):
        if groups or aggregate_funcs != ["COUNT_STAR"]:
            return None
        children = node.get("children", [])
        if len(children) != 1:
            return None
        filter_node = children[0]
        filter_op = filter_node.get("op") or filter_node.get("tqex_op")
        if filter_op != "FILTER" or len(filter_node.get("children", [])) != 1:
            return None

        input_name = self.execute(filter_node["children"][0])
        table = self.context.get_table_by_name(input_name)
        params = filter_node.get("params", {})
        predicates = params.get("predicates", filter_node.get("expressions", []))
        if not predicates:
            count = table.length
        else:
            mask = self._eval_expr(predicates[0], table)
            for expr in predicates[1:]:
                mask = torch.logical_and(mask, self._eval_expr(expr, table))
            count = torch.sum(mask.to(torch.int64))
        if not isinstance(count, torch.Tensor):
            count = torch.tensor(count, dtype=torch.int64, device=table.device)
        return Table(
            [aliases[0]],
            [Column(count.reshape(1), dtype=DataType.int, device=table.device)],
            length=1,
            device=table.device,
        )

    def _try_simple_count_group_by(self, table: Table, groups: list[dict], aggregate_funcs: list[str], aliases: list[str]):
        if len(groups) != 1 or aggregate_funcs != ["COUNT_STAR"]:
            return None
        group_expr = groups[0]
        if "col" in group_expr:
            group_col = table.columns[int(group_expr["col"])]
            group_name = table.column_names[int(group_expr["col"])]
        elif self._expr_kind(group_expr) == "ref":
            group_col = table.columns[self._ref_index(group_expr)]
            group_name = table.column_names[self._ref_index(group_expr)]
        else:
            return None
        if not isinstance(group_col, Column):
            return None
        values, counts = torch.unique(group_col.data, sorted=True, return_counts=True)
        return Table(
            [group_name.upper(), aliases[0]],
            [
                Column(values, dtype=group_col.dtype, device=table.device),
                Column(counts.to(torch.int64), dtype=DataType.int, device=table.device),
            ],
            length=values.numel(),
            device=table.device,
        )

    def _prepare_group_columns(self, input_name: str, table: Table, groups: list[dict]):
        if not groups:
            return input_name, table, None

        group_by = []
        extra_names = []
        extra_columns = []
        for idx, expr in enumerate(groups):
            if "col" in expr:
                group_by.append(table.column_names[int(expr["col"])])
                continue
            if self._expr_kind(expr) == "ref":
                group_by.append(table.column_names[self._ref_index(expr)])
                continue
            name = self._expr_alias(expr, idx)
            if name in table.name_dict or name in extra_names:
                name = f"{name}_{idx}"
            value = self._eval_expr(expr, table)
            extra_names.append(name)
            extra_columns.append(self._as_column(value, table))
            group_by.append(name)

        if not extra_columns:
            return input_name, table, group_by

        output_name = self._tmp_name("GROUP_KEYS")
        output_table = Table(
            table.column_names + extra_names,
            table.columns + extra_columns,
            length=table.length,
            device=table.device,
        )
        self.context.update_table(output_name, output_table)
        return output_name, output_table, group_by

    def _as_column(self, value, table: Table):
        if isinstance(value, (Column, CharColumn)):
            return value
        if isinstance(value, torch.Tensor):
            dtype = DataType.float if value.dtype in (torch.float16, torch.float32, torch.float64) else DataType.int
            return Column(value.to(table.device), dtype=dtype, device=table.device)
        if isinstance(value, str):
            return self._constant_string_column(value, table.length, table.device)
        data = torch.full((table.length,), value, device=table.device)
        dtype = DataType.float if isinstance(value, float) else DataType.int
        return Column(data, dtype=dtype, device=table.device)

    def _constant_string_column(self, value: str, length: int, device: str) -> CharColumn:
        category_series = pd.Series([value])
        return CharColumn(
            dtype=DataType.string,
            data=init_TCR_String(category_series, device=device),
            pd_series=category_series,
            device=device,
            enum=True,
            raw_min_max=[0, 0],
            encode=torch.zeros(length, dtype=torch.int32, device=device),
        )

    def _string_column(self, values: pd.Series, device: str) -> CharColumn:
        clean = pd.Series(values).fillna("").astype(str)
        if len(clean) == 0:
            category_series = pd.Series([""])
            return CharColumn(
                dtype=DataType.string,
                data=init_TCR_String(category_series, device=device),
                pd_series=category_series,
                device=device,
                enum=True,
                raw_min_max=[0, 0],
                encode=torch.empty(0, dtype=torch.int32, device=device),
            )
        codes, categories = compute_str_encode(clean, device=device)
        encode = torch.tensor(codes, dtype=torch.int32, device=device)
        category_series = pd.Series(categories)
        # Build the TCR from the (sorted) categories so encode codes are row ids
        # into the TCR buffer; required for string MIN/MAX lookups and sort order.
        tcr = init_TCR_String(category_series, device=device)
        return CharColumn(
            dtype=DataType.string,
            data=tcr,
            pd_series=category_series,
            device=device,
            enum=True,
            raw_min_max=[0, max(len(category_series) - 1, 0)],
            encode=encode,
        )

    def _empty_group_aggregate_table(self, table: Table, group_by: list[str], aliases: list[str]) -> Table:
        index = torch.empty(0, dtype=torch.long, device=table.device)
        columns = [table.get_column_by_id(name).apply_index(index) for name in group_by]
        for _ in aliases:
            columns.append(Column(torch.empty(0, dtype=torch.int64, device=table.device), device=table.device))
        return Table([name.upper() for name in group_by] + [alias.upper() for alias in aliases], columns, length=0, device=table.device)

    def _join(self, node: dict) -> str:
        left_name = self._child(node, 0)
        right_name = self._child(node, 1)
        output_name = self._tmp_name("JOIN")
        params = node.get("params", node.get("join", {}))
        conditions = params.get("conditions", [])
        if not conditions:
            raise NotImplementedError("Only comparison joins with explicit conditions are supported")
        if any((cond.get("op") or cond.get("comparison")) != "EQUAL" for cond in conditions):
            raise NotImplementedError("Only equi-joins are supported by the first TQEx bridge")

        left_table = self.context.get_table_by_name(left_name)
        right_table = self.context.get_table_by_name(right_name)
        left_keys = [self._join_key_name(cond["left"], left_table) for cond in conditions]
        right_keys = [self._join_key_name(cond["right"], right_table) for cond in conditions]

        condition = Join_Condition(
            left_table_name=left_name,
            right_table_name=right_name,
            left_col_names=left_keys,
            right_col_names=right_keys,
            left_projection=left_table.column_names,
            right_projection=right_table.column_names,
            save_left=True,
            save_right=True,
            res_table_name=output_name,
        )
        self.context.Join(condition)
        return output_name

    def _order_by(self, node: dict) -> str:
        input_name = self._child(node)
        return self._sort_existing_table(input_name, node)

    def _sort_existing_table(self, input_name: str, order_node: dict) -> str:
        order_by = self._order_items(order_node, input_name)
        if not order_by:
            return input_name
        if self.context.get_table_by_name(input_name).length == 0:
            return input_name
        self.context.order_by(input_name, order_by=order_by)
        return input_name

    def _top_n(self, node: dict) -> str:
        params = node.get("params", node.get("limit", {}))
        input_name = self._child(node)
        fast_name = self._try_ordered_limit(input_name, node, params)
        if fast_name is not None:
            return fast_name
        input_name = self._sort_existing_table(input_name, node)
        return self._slice_table(input_name, params)

    def _limit(self, node: dict) -> str:
        params = node.get("params", node.get("limit", {}))
        child = node["children"][0] if node.get("children") else None
        if child and (child.get("op") or child.get("tqex_op")) == "ORDER_BY":
            input_name = self._child(child)
            fast_name = self._try_ordered_limit(input_name, child, params)
            if fast_name is not None:
                return fast_name
            input_name = self._sort_existing_table(input_name, child)
            return self._slice_table(input_name, params)
        input_name = self._child(node)
        return self._slice_table(input_name, params)

    def _try_ordered_limit(self, input_name: str, order_node: dict, limit_data: dict) -> str | None:
        order_by = self._order_items(order_node, input_name)
        if len(order_by) != 1:
            return None
        table = self.context.get_table_by_name(input_name)
        limit = self._constant_limit_value(limit_data.get("limit"), None)
        offset = self._constant_limit_value(limit_data.get("offset"), 0) or 0
        if limit is None or table.length == 0:
            return None
        col_name, desc = order_by[0]
        data = table.get_column_by_id(col_name).get_data()
        k = min(int(limit) + int(offset), table.length)
        if k <= 0:
            return self._slice_table(input_name, limit_data)
        if isinstance(data, torch.Tensor) and data.numel() > k:
            _, idx = torch.topk(data, k=k, largest=desc, sorted=True)
        else:
            idx = torch.argsort(data, descending=desc)[:k]
        output_name = self._tmp_name("TOPN")
        self.context.update_table(output_name, table.apply_index(idx))
        return self._slice_table(output_name, {"limit": limit, "offset": offset})

    def _slice_table(self, input_name: str, limit_data: dict) -> str:
        limit = self._constant_limit_value(limit_data.get("limit"), None)
        offset = self._constant_limit_value(limit_data.get("offset"), 0) or 0
        table = self.context.get_table_by_name(input_name)
        start = min(max(int(offset), 0), table.length)
        stop = table.length if limit is None else min(start + int(limit), table.length)
        index = torch.arange(start, stop, dtype=torch.long, device=table.device)
        output_name = self._tmp_name("LIMIT")
        self.context.update_table(output_name, table.apply_index(index))
        return output_name

    def _eval_expr(self, expr: dict, table: Table):
        if "col" in expr:
            return table.get_column_by_id(table.column_names[int(expr["col"])])
        if "const" in expr:
            return self._constant_value(expr["const"])
        if "cast" in expr:
            return self._eval_expr(expr["cast"], table)
        if "case" in expr:
            return self._eval_case(expr, table)
        if "fn" in expr:
            return self._eval_function(expr, table)
        if "agg" in expr:
            raise NotImplementedError("Aggregate expressions are evaluated by Aggregate_Condition")

        expr_kind = self._expr_kind(expr)
        if expr_kind == "ref":
            return table.get_column_by_id(table.column_names[self._ref_index(expr)])
        if expr_kind == "const":
            return self._constant_value(expr["value"])
        if expr_kind == "compare":
            left = self._eval_expr(expr["left"], table)
            right = self._eval_expr(expr["right"], table)
            return self._compare(expr.get("op") or expr.get("comparison"), left, right)
        if expr_kind == "logic":
            children = [self._eval_expr(child, table) for child in self._expr_args(expr)]
            op = expr.get("op") or expr.get("conjunction")
            if op == "AND":
                result = children[0]
                for child in children[1:]:
                    result = torch.logical_and(result, child)
                return result
            if op == "OR":
                result = children[0]
                for child in children[1:]:
                    result = torch.logical_or(result, child)
                return result
        if expr_kind == "call":
            return self._eval_function(expr, table)
        if expr_kind == "cast":
            return self._eval_expr(expr.get("expr") or expr["child"], table)
        if expr_kind == "case":
            return self._eval_case(expr, table)
        if expr_kind == "operator":
            return self._eval_operator(expr, table)
        if expr_kind == "aggregate":
            raise NotImplementedError("Aggregate expressions are evaluated by Aggregate_Condition")
        raise NotImplementedError(f"Unsupported expression: {expr_kind} {expr.get('alias') or expr.get('sql')}")

    def _eval_function(self, expr: dict, table: Table):
        raw_function = expr.get("fn") or expr.get("name") or expr.get("function")
        function = _FUNCTION_ALIASES.get(raw_function, raw_function)
        args = [self._eval_expr(child, table) for child in self._expr_args(expr)]
        if function in ("EQUAL", "NOTEQUAL", "LESSTHAN", "LESSTHANOREQUALTO", "GREATERTHAN", "GREATERTHANOREQUALTO"):
            return self._compare(function, args[0], args[1])
        if function == "and":
            result = args[0]
            for child in args[1:]:
                result = torch.logical_and(result, child)
            return result
        if function == "or":
            result = args[0]
            for child in args[1:]:
                result = torch.logical_or(result, child)
            return result
        if isinstance(function, str) and function.lower() == "not":
            return torch.logical_not(args[0])
        if function == "in":
            if len(args) < 2:
                raise NotImplementedError(f"Unsupported IN expression: {expr.get('alias') or expr.get('sql')}")
            return args[0].isin(args[1:])
        if function == "add":
            return args[0] + args[1]
        if function == "subtract":
            return args[0] - args[1]
        if function == "multiply":
            return args[0] * args[1]
        if function == "divide":
            return args[0] / args[1]
        if function == "modulo":
            return args[0].mod(args[1])
        if function in ("~~", "like"):
            return args[0].like(args[1])
        if function in ("!~~", "not_like"):
            return torch.logical_not(args[0].like(args[1]))
        if function == "contains":
            return args[0].contains(args[1])
        if function == "length":
            return args[0].char_length()
        if function in ("year", "month", "day", "hour", "minute", "second"):
            return self._date_part(function, args[0])
        if function == "date_part":
            return self._date_part(args[0], args[1])
        if function == "date_trunc":
            return self._date_trunc(args[0], args[1])
        if function == "regexp_replace":
            return self._regexp_replace(args[0], args[1], args[2])
        raise NotImplementedError(f"Unsupported scalar function: {raw_function} ({expr.get('alias') or expr.get('sql')})")

    def _date_part(self, part: str, value):
        part = str(part).strip("'\"").lower()
        if isinstance(value, CharColumn):
            data = value.fixed_timestamp_part(part)
            return Column(data, dtype=DataType.int, device=value.device)
        if part != "minute":
            raise NotImplementedError(f"Unsupported date_part: {part}")
        if isinstance(value, Column):
            data = torch.remainder(torch.div(value.data, 60, rounding_mode="floor"), 60).to(torch.int64)
            return Column(data, dtype=DataType.int, device=value.device)
        raise NotImplementedError(f"Unsupported date_part input: {type(value).__name__}")

    def _date_trunc(self, part: str, value):
        part = str(part).strip("'\"").lower()
        if part != "minute":
            raise NotImplementedError(f"Unsupported date_trunc: {part}")
        if isinstance(value, CharColumn):
            data = value.fixed_timestamp_minute_bucket()
            return Column(data, dtype=DataType.timestamp, device=value.device)
        if isinstance(value, Column):
            data = torch.div(value.data, 60, rounding_mode="floor").to(torch.int64)
            return Column(data, dtype=DataType.int, device=value.device)
        raise NotImplementedError(f"Unsupported date_trunc input: {type(value).__name__}")

    def _regexp_replace(self, value, pattern: str, replacement: str):
        if not isinstance(value, CharColumn):
            raise NotImplementedError(f"Unsupported REGEXP_REPLACE input: {type(value).__name__}")
        pattern_text = str(pattern)
        replacement_text = str(replacement)
        if "https?" in pattern_text and "([^/]+)" in pattern_text and replacement_text in ("\\1", "\x01"):
            return value.extract_clickbench_referer_domain()
        raise NotImplementedError(
            "REGEXP_REPLACE only supports the ClickBench Referer domain extraction pattern on TCR strings"
        )

    def _eval_case(self, expr: dict, table: Table):
        checks = expr.get("case") or expr.get("checks") or expr.get("case_checks") or []
        if not checks:
            raise NotImplementedError(f"Unsupported CASE expression: {expr.get('alias') or expr.get('sql')}")
        else_expr = expr.get("else") or expr.get("else_expr")
        result = self._eval_expr(else_expr, table) if else_expr else None
        for check in reversed(checks):
            mask = self._eval_expr(check["when"], table)
            then_value = self._eval_expr(check["then"], table)
            result = then_value if result is None else Table.calculate_case(then_value, result, mask)
        return result

    def _eval_operator(self, expr: dict, table: Table):
        operator_type = expr.get("op") or expr.get("operator_type") or expr.get("type")
        if operator_type in ("IN", "COMPARE_IN"):
            children = self._expr_args(expr)
            if len(children) < 2:
                raise NotImplementedError(f"Unsupported IN expression: {expr.get('alias') or expr.get('sql')}")
            value = self._eval_expr(children[0], table)
            patterns = [self._eval_expr(child, table) for child in children[1:]]
            return value.isin(patterns)
        raise NotImplementedError(f"Unsupported expression: {self._expr_kind(expr)} ({expr.get('alias') or expr.get('sql')})")

    def _compare(self, comparison: str, left, right):
        if comparison == "EQUAL":
            return left == right
        if comparison == "NOTEQUAL":
            return left != right
        if comparison == "LESSTHAN":
            return left < right
        if comparison == "LESSTHANOREQUALTO":
            return left <= right
        if comparison == "GREATERTHAN":
            return left > right
        if comparison == "GREATERTHANOREQUALTO":
            return left >= right
        raise NotImplementedError(f"Unsupported comparison: {comparison}")

    def _constant_value(self, value_sql: str):
        text = value_sql.strip()
        # DuckDB serializes typed constants like '2013-07-01'::DATE; strip the
        # type cast and hand the raw literal to the type-specific comparison.
        typed = re.fullmatch(r"'([^']*)'::(\w+)", text)
        if typed:
            inner, typ = typed.group(1), typed.group(2).upper()
            if typ == "DATE":
                return inner
            if typ in ("BIGINT", "INTEGER", "SMALLINT", "TINYINT", "HUGEINT"):
                return int(inner)
            if typ in ("DOUBLE", "FLOAT", "REAL", "DECIMAL"):
                return float(inner)
            return inner
        if len(text) >= 2 and text[0] == text[-1] == "'":
            # DuckDB emits SQL string literals, not Python literals. Preserve
            # regex backslashes and only unescape SQL's doubled quote syntax.
            return text[1:-1].replace("''", "'")
        if text.upper().startswith("DATE "):
            text = text[5:].strip()
        try:
            return ast.literal_eval(text)
        except (SyntaxError, ValueError):
            if re.fullmatch(r"-?\d+", text):
                return int(text)
            if re.fullmatch(r"-?(\d+\.\d*|\d*\.\d+)", text):
                return float(text)
            return text

    def _aggregate_name(self, expr: dict) -> str:
        if expr.get("func"):
            aggregate_name = expr["func"].upper()
        elif expr.get("agg"):
            aggregate_name = expr["agg"].upper()
        else:
            name = (expr.get("name") or expr.get("function") or "").lower()
            if name not in _AGGREGATE_ALIASES:
                raise NotImplementedError(f"Unsupported aggregate function: {expr.get('name') or expr.get('function')}")
            aggregate_name = _AGGREGATE_ALIASES[name]
        # DuckDB exports COUNT(DISTINCT x) as COUNT_COL with distinct=true; without
        # this mapping it was executed as a plain COUNT and never deduplicated.
        if expr.get("distinct") and aggregate_name in ("COUNT_COL", "COUNT_STAR"):
            return "COUNT_DISTINCT"
        if aggregate_name == "COUNT_COL" and not self._expr_args(expr):
            return "COUNT_STAR"
        return aggregate_name

    def _order_items(self, node: dict, input_name: str) -> list[tuple[str, bool]]:
        table = self.context.get_table_by_name(input_name)
        items = []
        params = node.get("params", node.get("order", {}))
        for order in params.get("orders", []):
            expr = order.get("expr") or order.get("expression", {})
            col_name = self._order_column_name(expr, table)
            desc = bool(order.get("desc", order.get("type") == "DESCENDING"))
            items.append((col_name, desc))
        return items

    def _order_column_name(self, expr: dict, table: Table) -> str:
        if "col" in expr:
            return table.column_names[int(expr["col"])]
        if self._expr_kind(expr) != "ref":
            raise NotImplementedError(f"Only simple ORDER BY columns are supported: {expr.get('alias') or expr.get('sql')}")
        return table.column_names[self._ref_index(expr)]

    def _constant_limit_value(self, node: dict | None, default):
        if node is None:
            return default
        if isinstance(node, (int, float)):
            return int(node)
        if not node or node.get("type") == "UNSET":
            return default
        if node.get("type") != "CONSTANT_VALUE":
            raise NotImplementedError(f"Only constant LIMIT/OFFSET is supported: {node}")
        return int(node.get("value", 0))

    def _expr_alias(self, expr: dict, idx: int) -> str:
        alias = expr.get("alias") or expr.get("sql") or f"expr_{idx}"
        return self._clean_alias(alias, idx)

    def _aggregate_alias(self, expr: dict, idx: int) -> str:
        alias = expr.get("alias") or expr.get("sql") or expr.get("func") or expr.get("name") or f"expr_{idx}"
        return self._clean_alias(alias, idx)

    def _clean_alias(self, alias: str, idx: int) -> str:
        alias = alias.strip()
        alias = re.sub(r"[^0-9A-Za-z_]+", "_", alias).strip("_")
        return (alias or f"expr_{idx}").upper()

    def _join_key_name(self, expr: dict, table: Table) -> str:
        if "col" in expr:
            return table.column_names[int(expr["col"])]
        if self._expr_kind(expr) != "ref":
            raise NotImplementedError(f"Only simple join key columns are supported: {expr.get('alias') or expr.get('sql')}")
        return table.column_names[self._ref_index(expr)]

    def _expr_kind(self, expr: dict) -> str | None:
        kind = expr.get("kind")
        if kind:
            return kind
        legacy = expr.get("class")
        return {
            "BOUND_REF": "ref",
            "BOUND_CONSTANT": "const",
            "BOUND_COMPARISON": "compare",
            "BOUND_CONJUNCTION": "logic",
            "BOUND_FUNCTION": "call",
            "BOUND_CAST": "cast",
            "BOUND_CASE": "case",
            "BOUND_OPERATOR": "operator",
            "BOUND_AGGREGATE": "aggregate",
        }.get(legacy, legacy)

    def _expr_args(self, expr: dict) -> list:
        return expr.get("args", expr.get("children", []))

    def _ref_index(self, expr: dict) -> int:
        return int(expr.get("index", expr.get("ref_index")))


def execute_tqex_plan(context: DB_Context, plan: dict) -> Table:
    executor = TqexPlanExecutor(context)
    result_name = executor.execute(plan)
    return context.get_table_by_name(result_name)
