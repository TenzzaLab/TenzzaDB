import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.native import libtorch_backend
from src.storage import Column, DataType
from src.storage.util import mask2index


_SCATTER_AGGREGATE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "execution"
    / "operator"
    / "aggregate"
    / "Aggregate_Methods"
    / "Scatter_Aggregate.py"
)
_SCATTER_AGGREGATE_SPEC = importlib.util.spec_from_file_location(
    "scatter_aggregate_module_for_test", _SCATTER_AGGREGATE_PATH
)
assert _SCATTER_AGGREGATE_SPEC is not None and _SCATTER_AGGREGATE_SPEC.loader is not None
scatter_aggregate_module = importlib.util.module_from_spec(_SCATTER_AGGREGATE_SPEC)
_SCATTER_AGGREGATE_SPEC.loader.exec_module(scatter_aggregate_module)


class LibtorchBackendTests(unittest.TestCase):
    def assertCountDistinctCases(self, count_distinct, device: str) -> None:
        interleaved_data = torch.tensor([1, 1, 1], dtype=torch.int64, device=device)
        interleaved_groups = torch.tensor([0, 1, 0], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(count_distinct(interleaved_data, interleaved_groups, 2), torch.tensor([1, 1], device=device))
        )

        code_data = torch.tensor([7, 7, 7, 7], dtype=torch.int32, device=device)
        code_groups = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(count_distinct(code_data, code_groups, 2), torch.tensor([1, 1], device=device))
        )

        empty = torch.empty(0, dtype=torch.int64, device=device)
        self.assertTrue(torch.equal(count_distinct(empty, empty, 0), torch.empty(0, dtype=torch.int64, device=device)))

    def assertGroupedNumericReduceCases(self, grouped_numeric_reduce, device: str) -> None:
        int_data = torch.tensor([-3, 5, -7, 11], dtype=torch.int32, device=device)
        int_groups = torch.tensor([0, 2, 0, 2], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(int_data, int_groups, 4, "sum"),
                torch.tensor([-10, 0, 16, 0], dtype=torch.int32, device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(int_data, int_groups, 4, "min"),
                torch.tensor([-7, 0, 5, 0], dtype=torch.int32, device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(int_data, int_groups, 4, "max"),
                torch.tensor([-3, 0, 11, 0], dtype=torch.int32, device=device),
            )
        )

        float_data = torch.tensor([1.5, -2.25, 3.75], dtype=torch.float32, device=device)
        float_groups = torch.tensor([0, 2, 0], dtype=torch.int64, device=device)
        self.assertTrue(
            torch.allclose(
                grouped_numeric_reduce(float_data, float_groups, 4, "sum"),
                torch.tensor([5.25, 0.0, -2.25, 0.0], dtype=torch.float32, device=device),
            )
        )
        self.assertTrue(
            torch.allclose(
                grouped_numeric_reduce(float_data, float_groups, 4, "min"),
                torch.tensor([1.5, 0.0, -2.25, 0.0], dtype=torch.float32, device=device),
            )
        )
        self.assertTrue(
            torch.allclose(
                grouped_numeric_reduce(float_data, float_groups, 4, "max"),
                torch.tensor([3.75, 0.0, -2.25, 0.0], dtype=torch.float32, device=device),
            )
        )

        empty = torch.empty(0, dtype=torch.int64, device=device)
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(empty, empty, 0, "sum"),
                torch.empty(0, dtype=torch.int64, device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                grouped_numeric_reduce(empty, empty, 3, "sum"),
                torch.zeros(3, dtype=torch.int64, device=device),
            )
        )

    def test_optional_missing_probe_retries_after_library_appears(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            library = Path(temp_dir) / "libtqex_libtorch.so"
            with (
                patch.dict(os.environ, {"TQEX_LIBTORCH_LIBRARY": str(library)}, clear=False),
                patch.object(libtorch_backend, "_load_attempted", False),
                patch.object(libtorch_backend, "_loaded", False),
                patch.object(libtorch_backend, "_load_error", None),
                patch.object(libtorch_backend, "_attempted_path", None, create=True),
            ):
                self.assertFalse(libtorch_backend.load(required=False))
                library.touch()
                with patch.object(libtorch_backend.torch.ops, "load_library") as load_library:
                    self.assertTrue(libtorch_backend.load(required=False))
                load_library.assert_called_once_with(str(library.resolve()))

    def test_required_mode_rejects_missing_library(self):
        missing = Path(tempfile.gettempdir()) / "tqex-missing-libtorch.so"
        env = os.environ.copy()
        env["TQEX_REQUIRE_LIBTORCH"] = "1"
        env["TQEX_LIBTORCH_LIBRARY"] = str(missing)
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch; from src.native import libtorch_backend as b; "
                "b.filter_indices(torch.tensor([True]))",
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            capture_output=True,
            text=True,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("TQEX LibTorch backend is unavailable", result.stderr)

    def test_python_fallback_matches_torch(self):
        data = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
        mask = torch.tensor([True, False, True, False])
        index = torch.tensor([3, 1], dtype=torch.int64)

        with patch.object(libtorch_backend, "_load_native_library", return_value=False):
            self.assertTrue(torch.equal(libtorch_backend.filter_indices(mask), torch.tensor([0, 2])))
            self.assertTrue(torch.equal(libtorch_backend.filter_values(data, mask), data[mask]))
            self.assertTrue(torch.equal(libtorch_backend.gather_rows(data, index), data[index]))

    def test_storage_filter_path_uses_backend_contract(self):
        data = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
        mask = torch.tensor([True, False, True, False])
        column = Column(data, dtype=DataType.int, device="cpu")

        self.assertTrue(torch.equal(mask2index(mask), torch.tensor([0, 2])))
        self.assertTrue(torch.equal(column.apply_mask(mask).data, torch.tensor([10, 30])))

    def test_native_cpu_ops_match_torch(self):
        required = os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1"
        if not libtorch_backend.load(required=required):
            self.skipTest("LibTorch shared library has not been built")

        data = torch.tensor([3, 5, 7, 11], dtype=torch.int64)
        mask = torch.tensor([False, True, True, False])
        index = torch.tensor([3, 0], dtype=torch.int64)
        self.assertEqual(libtorch_backend.backend_name(), "libtorch")
        self.assertTrue(torch.equal(libtorch_backend.filter_indices(mask), torch.nonzero(mask).flatten()))
        self.assertTrue(torch.equal(libtorch_backend.filter_values(data, mask), data[mask]))
        self.assertTrue(torch.equal(libtorch_backend.gather_rows(data, index), data[index]))

        distinct_data = torch.tensor([1, 1, 2, 1, 3, 3], dtype=torch.int64)
        group_id = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
        self.assertTrue(
            torch.equal(
                libtorch_backend.count_distinct(distinct_data, group_id, 2),
                torch.tensor([2, 2], dtype=torch.int64),
            )
        )
        self.assertCountDistinctCases(libtorch_backend.count_distinct, "cpu")
        self.assertGroupedNumericReduceCases(libtorch_backend.grouped_numeric_reduce, "cpu")
        enum_encode = torch.tensor([2, 0, 2, 1, 1], dtype=torch.int32)
        enum_groups = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64)
        self.assertTrue(
            torch.equal(
                libtorch_backend.string_minmax_representatives(
                    enum_encode, enum_groups, 2, is_enum=True, is_min=True
                ),
                torch.tensor([0, 1], dtype=torch.int64),
            )
        )
        self.assertTrue(
            torch.equal(
                libtorch_backend.string_minmax_representatives(
                    enum_encode, enum_groups, 2, is_enum=True, is_min=False
                ),
                torch.tensor([2, 2], dtype=torch.int64),
            )
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_native_cuda_ops_match_torch(self):
        libtorch_backend.load(required=True)
        data = torch.arange(1024, device="cuda:0")
        mask = data.remainder(3).eq(0)
        index = torch.tensor([1000, 7, 3], device="cuda:0")
        self.assertTrue(torch.equal(libtorch_backend.filter_indices(mask), torch.nonzero(mask).flatten()))
        self.assertTrue(torch.equal(libtorch_backend.filter_values(data, mask), data[mask]))
        self.assertTrue(torch.equal(libtorch_backend.gather_rows(data, index), data[index]))
        distinct_data = torch.tensor([1, 1, 2, 1, 3, 3], device="cuda:0")
        group_id = torch.tensor([0, 0, 0, 1, 1, 1], device="cuda:0")
        self.assertTrue(
            torch.equal(
                libtorch_backend.count_distinct(distinct_data, group_id, 2),
                torch.tensor([2, 2], device="cuda:0"),
            )
        )
        self.assertCountDistinctCases(libtorch_backend.count_distinct, "cuda:0")
        self.assertGroupedNumericReduceCases(libtorch_backend.grouped_numeric_reduce, "cuda:0")

    def test_python_fallback_grouped_numeric_reduce_matches(self):
        with patch.object(libtorch_backend, "_load_native_library", return_value=False):
            self.assertGroupedNumericReduceCases(libtorch_backend.grouped_numeric_reduce, "cpu")

    def test_python_fallback_string_minmax_representatives(self):
        encode = torch.tensor([5, 5, 2, 2], dtype=torch.int64)
        group_id = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
        with patch.object(libtorch_backend, "_load_native_library", return_value=False):
            minimum = libtorch_backend.string_minmax_representatives(
                encode, group_id, 2, is_enum=False, is_min=True
            )
            maximum = libtorch_backend.string_minmax_representatives(
                encode, group_id, 2, is_enum=False, is_min=False
            )
        self.assertTrue(torch.equal(minimum, torch.tensor([2, 2])))
        self.assertTrue(torch.equal(maximum, torch.tensor([0, 0])))

    def test_python_fallback_count_distinct_handles_interleaving(self):
        data = torch.tensor([1, 1, 1], dtype=torch.int64)
        group_id = torch.tensor([0, 1, 0], dtype=torch.int64)
        with patch.object(libtorch_backend, "_load_native_library", return_value=False):
            result = libtorch_backend.count_distinct(data, group_id, 2)
            code_result = libtorch_backend.count_distinct(
                torch.tensor([7, 7, 7, 7], dtype=torch.int32),
                torch.tensor([0, 1, 0, 1], dtype=torch.int64),
                2,
            )
        self.assertTrue(torch.equal(result, torch.tensor([1, 1])))
        self.assertTrue(torch.equal(code_result, torch.tensor([1, 1])))

    def test_scatter_aggregate_routes_numeric_grouped_reduce_and_promotes_avg(self):
        data = torch.tensor([2**62, 2**62], dtype=torch.int64)
        group_id = torch.tensor([0, 0], dtype=torch.int64)
        expected = torch.tensor([2**62], dtype=torch.float64)
        apply_scatter_aggregate = getattr(scatter_aggregate_module, "__apply_scatter_aggregate")

        def fake_grouped_numeric_reduce(called_data, called_group_id, called_group_num, called_reduce):
            self.assertEqual(called_data.dtype, torch.float64)
            self.assertTrue(torch.equal(called_group_id, group_id))
            self.assertEqual(called_group_num, 1)
            self.assertEqual(called_reduce, "SUM")
            return expected.clone()

        with patch.object(libtorch_backend, "grouped_numeric_reduce", side_effect=fake_grouped_numeric_reduce):
            result = apply_scatter_aggregate(data, 1, group_id, "AVG")

        self.assertEqual(result.get_data().dtype, torch.float64)
        self.assertEqual(result.dtype, DataType.float)
        self.assertTrue(torch.equal(result.get_data(), expected))


if __name__ == "__main__":
    unittest.main()
