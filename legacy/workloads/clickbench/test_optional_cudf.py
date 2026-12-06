import builtins
import importlib
import sys
import unittest

import pandas as pd


class OptionalCudfTests(unittest.TestCase):
    def setUp(self):
        self._original_import = builtins.__import__
        self._original_module = sys.modules.get("src.storage.tensor_string")
        self._original_storage_module = sys.modules.get("src.storage")

    def tearDown(self):
        builtins.__import__ = self._original_import
        if self._original_module is not None:
            sys.modules["src.storage.tensor_string"] = self._original_module
        else:
            sys.modules.pop("src.storage.tensor_string", None)
        if self._original_storage_module is not None:
            sys.modules["src.storage"] = self._original_storage_module
        else:
            sys.modules.pop("src.storage", None)

    def _block_cudf_import(self, name, globals=None, locals=None, fromlist=(), level=0):
        if name == "cudf" or name.startswith("cudf."):
            raise ImportError("No module named cudf")
        return self._original_import(name, globals, locals, fromlist, level)

    def test_tensor_string_imports_without_cudf(self):
        builtins.__import__ = self._block_cudf_import
        sys.modules.pop("src.storage.tensor_string", None)
        sys.modules.pop("src.storage", None)

        module = importlib.import_module("src.storage.tensor_string")

        self.assertTrue(hasattr(module, "compute_str_encode"))

    def test_compute_str_encode_falls_back_to_pandas_when_cudf_missing(self):
        builtins.__import__ = self._block_cudf_import
        sys.modules.pop("src.storage.tensor_string", None)
        sys.modules.pop("src.storage", None)

        module = importlib.import_module("src.storage.tensor_string")

        original_cuda_available = module.torch.cuda.is_available
        module.torch.cuda.is_available = lambda: True
        try:
            codes, categories = module.compute_str_encode(pd.Series(["b", "a", "b"]))
        finally:
            module.torch.cuda.is_available = original_cuda_available

        self.assertEqual(codes.tolist(), [1, 0, 1])
        self.assertEqual(categories.tolist(), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
