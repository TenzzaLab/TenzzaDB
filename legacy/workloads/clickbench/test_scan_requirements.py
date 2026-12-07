import unittest

from src.planner.scan_requirements import ScanRequirement, collect_scan_requirements


class ScanRequirementTests(unittest.TestCase):
    def test_filters_count_star_rowid_sentinel_and_returns_tuple(self):
        plan = {
            "op": "TABLE_SCAN",
            "params": {
                "table_name": "hits",
                "column_ids": [18446744073709551615],
            },
        }

        requirements = collect_scan_requirements(plan)

        self.assertIsInstance(requirements, tuple)
        self.assertEqual(requirements, (ScanRequirement("HITS", source_column_ids=()),))

    def test_scan_requirement_exposes_source_column_ids_and_column_ids_alias(self):
        requirement = ScanRequirement("hits", source_column_ids=[2, 0])

        self.assertEqual(requirement.table_name, "HITS")
        self.assertEqual(requirement.source_column_ids, (2, 0))
        self.assertEqual(requirement.column_ids, (2, 0))

    def test_collects_scans_in_depth_first_left_to_right_order(self):
        plan = {
            "op": "ROOT",
            "children": [
                {
                    "op": "FILTER",
                    "children": [
                        {
                            "op": "TABLE_SCAN",
                            "params": {
                                "table_name": "lineitem",
                                "column_ids": [2, 0],
                            },
                        }
                    ],
                },
                {
                    "op": "JOIN",
                    "children": [
                        {
                            "op": "TABLE_SCAN",
                            "params": {
                                "table": "orders",
                                "projection_ids": [1],
                            },
                        },
                        {
                            "op": "TABLE_SCAN",
                            "params": {
                                "table_name": "supplier",
                                "column_ids": [],
                            },
                        },
                    ],
                },
            ],
        }

        self.assertEqual(
            collect_scan_requirements(plan),
            (
                ScanRequirement("LINEITEM", source_column_ids=(2, 0)),
                ScanRequirement("ORDERS", source_column_ids=(1,)),
                ScanRequirement("SUPPLIER", source_column_ids=()),
            ),
        )

    def test_rejects_negative_and_non_integer_column_ids(self):
        with self.assertRaises(ValueError):
            collect_scan_requirements(
                {"op": "TABLE_SCAN", "params": {"table_name": "hits", "column_ids": [0, -1]}}
            )

        with self.assertRaises(ValueError):
            collect_scan_requirements(
                {"op": "TABLE_SCAN", "params": {"table_name": "hits", "column_ids": [1, "two"]}}
            )

    def test_rejects_missing_table_name(self):
        with self.assertRaises(ValueError):
            collect_scan_requirements({"op": "TABLE_SCAN", "params": {"column_ids": [0]}})

    def test_preserves_repeated_scans_on_same_table(self):
        plan = {
            "op": "JOIN",
            "children": [
                {
                    "op": "TABLE_SCAN",
                    "params": {"table_name": "hits", "column_ids": [0, 1]},
                },
                {
                    "op": "FILTER",
                    "children": [
                        {
                            "op": "TABLE_SCAN",
                            "params": {"table_name": "hits", "column_ids": [0, 2]},
                        }
                    ],
                },
            ],
        }

        self.assertEqual(
            collect_scan_requirements(plan),
            (
                ScanRequirement("HITS", (0, 1)),
                ScanRequirement("HITS", (0, 2)),
            ),
        )


if __name__ == "__main__":
    unittest.main()
