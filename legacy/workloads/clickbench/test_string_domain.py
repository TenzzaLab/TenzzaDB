import unittest
from unittest.mock import patch

import pandas as pd
import torch

from src.storage import CharColumn, DataType, compute_str_encode, init_TCR_String
from src.storage.tensor_string import VarChar_String


class StringDomainTests(unittest.TestCase):
    def test_domain_extraction_compacts_duplicate_input_codes_first(self):
        values = pd.Series(
            [
                "http://www.example.com/a",
                "http://www.example.com/a",
                "https://other.org/x",
            ],
            dtype="string",
        )
        codes, categories = compute_str_encode(values, device="cpu")
        column = CharColumn(
            dtype=DataType.string,
            data=init_TCR_String(values, device="cpu"),
            pd_series=values,
            device="cpu",
            enum=False,
            raw_min_max=[0, len(categories) - 1],
            encode=torch.tensor(codes, dtype=torch.int32),
        )
        calls = []
        original = VarChar_String.extract_clickbench_referer_domain

        def recording_extract(instance, index=None):
            calls.append((instance.str_num, None if index is None else index.numel()))
            return original(instance, index=index)

        with patch.object(VarChar_String, "extract_clickbench_referer_domain", recording_extract):
            result = column.extract_clickbench_referer_domain()
            cached_result = column.extract_clickbench_referer_domain()

        self.assertEqual(calls, [(2, None)])
        self.assertEqual(result.get_result_cpu_strings().tolist(), ["example.com", "example.com", "other.org"])
        self.assertEqual(
            cached_result.get_result_cpu_strings().tolist(),
            ["example.com", "example.com", "other.org"],
        )
        self.assertEqual(result.data.str_num, 2)


if __name__ == "__main__":
    unittest.main()
