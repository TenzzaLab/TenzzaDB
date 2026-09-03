import sys
import unittest
from pathlib import Path


SCRIPT_DIR = (
    Path(__file__).resolve().parents[1]
    / "scripts/experiments/jsonbench/experiment_5090_v3"
)
sys.path.insert(0, str(SCRIPT_DIR))

from run_aux_baseline import normalize_plus_output, normalize_plus_rows


class JsonBenchAuxPlusNormalizationTest(unittest.TestCase):
    def test_json_outputs_match_reference_types(self):
        reference = [
            {"image_count": 0, "has_aspect_ratio": False, "count": 9},
            {"image_count": 2, "has_aspect_ratio": True, "count": 3},
        ]
        raw = (
            '[{"image_count":"2","has_aspect_ratio":true,"count":3},'
            '{"image_count":0,"has_aspect_ratio":false,"count":9}]'
        )
        self.assertEqual(
            normalize_plus_output("DuckDB", "Q11", raw),
            normalize_plus_rows("Q11", reference),
        )
        self.assertEqual(
            normalize_plus_output("MongoDB", "Q11", raw),
            normalize_plus_rows("Q11", reference),
        )

    def test_postgres_tsv_booleans_match_reference(self):
        reference = [
            {"has_tags": False, "has_facets": False, "count": 20},
            {"has_tags": True, "has_facets": False, "count": 2},
        ]
        raw = "f\tf\t20\nt\tf\t2\n"
        self.assertEqual(
            normalize_plus_output("PostgreSQL", "Q10", raw),
            normalize_plus_rows("Q10", reference),
        )


if __name__ == "__main__":
    unittest.main()
