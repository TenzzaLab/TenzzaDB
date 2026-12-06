import ast
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parent / "queries" / "Q14.py"


class LegacyQ14DateWindowTests(unittest.TestCase):
    def test_filter1_uses_the_canonical_september_1995_shipdate_window(self):
        module = ast.parse(MODULE_PATH.read_text(encoding="utf-8"), filename=str(MODULE_PATH))
        filter1 = next(
            node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "filter1"
        )
        mask_assignment = next(
            node
            for node in filter1.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "mask" for target in node.targets)
        )
        logical_and = mask_assignment.value
        self.assertIsInstance(logical_and, ast.Call)
        self.assertIsInstance(logical_and.func, ast.Attribute)
        self.assertEqual(logical_and.func.attr, "logical_and")
        self.assertEqual(len(logical_and.args), 2)

        lower, upper = logical_and.args
        self.assertIsInstance(lower, ast.Compare)
        self.assertIsInstance(upper, ast.Compare)
        self.assertEqual(len(lower.ops), 1)
        self.assertEqual(len(upper.ops), 1)
        self.assertIsInstance(lower.ops[0], ast.GtE)
        self.assertIsInstance(upper.ops[0], ast.Lt)
        self.assertEqual(lower.comparators[0].value, 19950901)
        self.assertEqual(upper.comparators[0].value, 19951001)

        for comparison in (lower, upper):
            self.assertIsInstance(comparison.left, ast.Call)
            self.assertIsInstance(comparison.left.func, ast.Attribute)
            self.assertEqual(comparison.left.func.attr, "get_column_by_id")
            self.assertEqual(comparison.left.args[0].value, "l_shipdate")


if __name__ == "__main__":
    unittest.main()
