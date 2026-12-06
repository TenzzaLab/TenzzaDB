import unittest

import torch

from src.Query_Context import DB_Context, Table_Manager
from src.planner.scan_requirements import DUCKDB_ROWID_SENTINEL
from src.planner.tqex_node_factory import TqexPlanExecutor
from src.storage import Column, Table


def _make_table(column_names):
    columns = []
    for offset, _ in enumerate(column_names):
        columns.append(Column(torch.tensor([offset + 1, offset + 2, offset + 3]), device="cpu"))
    return Table(column_names=list(column_names), columns=columns, device="cpu")


class PlanContextTests(unittest.TestCase):
    def test_sql_string_constants_preserve_regex_backslashes(self):
        context = DB_Context(device="cpu", table_names=[], table_list=[])
        executor = TqexPlanExecutor(context)

        self.assertEqual(executor._constant_value(r"'^https?://(?:www\.)'"), r"^https?://(?:www\.)")
        self.assertEqual(executor._constant_value(r"'\1'"), r"\1")
        self.assertEqual(executor._constant_value("'O''Reilly'"), "O'Reilly")

    def test_table_memory_occupation_uses_column_memory_contract(self):
        table = _make_table(["C0", "C1"])

        self.assertEqual(
            table.memory_occupation(),
            sum(column.get_memory_occupation() for column in table.columns),
        )

    def test_create_new_context_from_plan_preserves_scan_order(self):
        source_table = _make_table(["C0", "C1", "C2"])
        manager = Table_Manager("db")
        manager.get_table = lambda table_name: source_table  # type: ignore[assignment]

        plan = {
            "op": "TABLE_SCAN",
            "params": {"table_name": "hits", "column_ids": [2, 0]},
        }

        context = manager.create_new_context_from_plan(plan, "cpu")
        table = context.get_table_by_name("HITS")

        self.assertEqual(context.scan_column_ids["HITS"], (2, 0))
        self.assertEqual(table.column_names, ["C2", "C0"])
        self.assertEqual(table.length, source_table.length)

    def test_create_new_context_from_plan_uses_single_sentinel_for_count_star(self):
        source_table = _make_table(["C0", "C1", "C2"])
        manager = Table_Manager("db")
        manager.get_table = lambda table_name: source_table  # type: ignore[assignment]

        plan = {
            "op": "TABLE_SCAN",
            "params": {"table_name": "hits", "column_ids": [DUCKDB_ROWID_SENTINEL]},
        }

        context = manager.create_new_context_from_plan(plan, "cpu")
        table = context.get_table_by_name("HITS")

        self.assertEqual(context.scan_column_ids["HITS"], ())
        self.assertEqual(len(table.column_names), 1)
        self.assertEqual(table.length, source_table.length)

    def test_create_new_context_from_plan_rejects_out_of_range_source_column_ids(self):
        source_table = _make_table(["C0", "C1", "C2"])
        manager = Table_Manager("db")
        manager.get_table = lambda table_name: source_table  # type: ignore[assignment]

        with self.assertRaises(ValueError):
            manager.create_new_context_from_plan(
                {
                    "op": "TABLE_SCAN",
                    "params": {"table_name": "hits", "column_ids": [3]},
                },
                "cpu",
            )

    def test_repeated_scans_get_distinct_resident_bindings(self):
        source_table = _make_table(["C0", "C1", "C2"])
        manager = Table_Manager("db")
        manager.get_table = lambda table_name: source_table  # type: ignore[assignment]
        plan = {
            "op": "JOIN",
            "children": [
                {"op": "TABLE_SCAN", "params": {"table": "hits", "column_ids": [0]}},
                {"op": "TABLE_SCAN", "params": {"table": "hits", "column_ids": [2]}},
            ],
        }

        context = manager.create_new_context_from_plan(plan, "cpu")
        executor = TqexPlanExecutor(context)
        left_name = executor.execute(plan["children"][0])
        right_name = executor.execute(plan["children"][1])

        self.assertEqual(
            context.scan_table_bindings["HITS"],
            ("HITS__TQEX_SCAN_0", "HITS__TQEX_SCAN_1"),
        )
        self.assertNotEqual(left_name, right_name)
        self.assertEqual(context.get_table_by_name(left_name).column_names, ["C0"])
        self.assertEqual(context.get_table_by_name(right_name).column_names, ["C2"])

    def test_multi_key_top_n_executes_its_scan_child_once(self):
        source_table = _make_table(["C0", "C1"])
        manager = Table_Manager("db")
        manager.get_table = lambda table_name: source_table  # type: ignore[assignment]
        plan = {
            "op": "TOP_N",
            "params": {
                "orders": [
                    {"expr": {"col": 0}, "desc": False},
                    {"expr": {"col": 1}, "desc": False},
                ],
                "limit": 2,
                "offset": 0,
            },
            "children": [
                {"op": "TABLE_SCAN", "params": {"table": "hits", "column_ids": [0, 1]}}
            ],
        }
        context = manager.create_new_context_from_plan(plan, "cpu")

        output_name = TqexPlanExecutor(context).execute(plan)

        self.assertEqual(context.get_table_by_name(output_name).length, 2)

    def test_clone_preserves_scan_metadata_and_table_scan_maps_source_ids(self):
        table = _make_table(["SEARCHPHRASE", "USERID"])
        context = DB_Context(
            device="cpu",
            table_names=["HITS"],
            table_list=[table],
            scan_column_ids={"hits": (56, 11)},
        )

        clone = context.clone()
        self.assertEqual(clone.scan_column_ids, {"HITS": (56, 11)})

        executor = TqexPlanExecutor(clone)
        output_name = executor.execute(
            {
                "op": "TABLE_SCAN",
                "params": {"table_name": "hits", "column_ids": [11, 56]},
            }
        )

        projected = clone.get_table_by_name(output_name)
        self.assertEqual(projected.column_names, ["USERID", "SEARCHPHRASE"])


if __name__ == "__main__":
    unittest.main()
