"""Immutable numeric-rank C ABI ownership, admission, and identity contracts.

Packed sorting/grouping and original integer output are exercised by the
matching tests in test_libtorch_multi_key_count_once_c_api.py.
"""

import ctypes
import unittest

import torch

from test_workloads.clickbench import test_libtorch_batch_c_api as batch_api


ERROR_CAPACITY = 256
MAX_ROWS = 2097152


class NumericRankMetadata(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("abi_version", ctypes.c_uint32),
        ("semantics", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("source_scalar_type", ctypes.c_int32),
        ("device_index", ctypes.c_int32),
        ("row_count", ctypes.c_int64),
        ("cardinality", ctypes.c_int64),
        ("owned_tensor_bytes", ctypes.c_int64),
        ("source_logical_bytes", ctypes.c_int64),
        ("build_estimated_tensor_bytes", ctypes.c_int64),
    ]


class NumericOrderRankCApiTests(unittest.TestCase):
    # Reuse the existing resident-batch fixture methods, without inheriting and
    # accidentally rerunning the entire batch contract suite in this module.
    create_batch = batch_api.ResidentBatchCApiTests.create_batch
    add_column = batch_api.ResidentBatchCApiTests.add_column
    capture_page = batch_api.ResidentBatchCApiTests.capture_page
    attach_page = batch_api.ResidentBatchCApiTests.attach_page
    export_selection = batch_api.ResidentBatchCApiTests.export_selection
    intersect_bool_selection = batch_api.ResidentBatchCApiTests.intersect_bool_selection

    @classmethod
    def setUpClass(cls):
        batch_api.ResidentBatchCApiTests.setUpClass()
        cls.library = batch_api.ResidentBatchCApiTests.library
        lib = cls.library
        if not hasattr(lib, "tqex_numeric_order_rank_c_api_version"):
            raise AssertionError("built LibTorch library has no numeric rank ABI")
        lib.tqex_numeric_order_rank_c_api_version.restype = ctypes.c_uint32
        lib.tqex_numeric_order_rank_estimate.argtypes = [
            ctypes.c_int64, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.tqex_numeric_order_rank_estimate.restype = ctypes.c_int32
        lib.tqex_numeric_order_rank_create.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.tqex_numeric_order_rank_create.restype = ctypes.c_int32
        lib.tqex_numeric_order_rank_get_metadata.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(NumericRankMetadata),
            ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.tqex_numeric_order_rank_get_metadata.restype = ctypes.c_int32
        lib.tqex_numeric_order_rank_matches_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.tqex_numeric_order_rank_matches_batch.restype = ctypes.c_int32
        lib.tqex_numeric_order_rank_destroy.argtypes = [ctypes.c_void_p]
        lib.tqex_numeric_order_rank_destroy.restype = None

    def _estimate(self, rows, scalar_type):
        owned, build = ctypes.c_int64(-1), ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_numeric_order_rank_estimate(
            rows, scalar_type, ctypes.byref(owned), ctypes.byref(build),
            error, len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return owned.value, build.value

    def _create_rank(self, batch, slot, owned, build):
        rank = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_numeric_order_rank_create(
            batch, slot, owned, build, ctypes.byref(rank), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        self.assertTrue(rank.value)
        return rank

    def _metadata(self, rank):
        metadata = NumericRankMetadata()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_numeric_order_rank_get_metadata(
            rank, ctypes.byref(metadata), ctypes.sizeof(metadata), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return metadata

    def _matches(self, rank, batch, slot):
        matches = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_numeric_order_rank_matches_batch(
            rank, batch, slot, ctypes.byref(matches), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return matches.value

    def test_version_estimates_and_invalid_requests(self):
        self.assertEqual(self.library.tqex_numeric_order_rank_c_api_version(), 1)
        self.assertEqual(ctypes.sizeof(NumericRankMetadata), 64)
        for rows in (0, 1, MAX_ROWS):
            for scalar_type in (1, 2):
                self.assertEqual(
                    self._estimate(rows, scalar_type),
                    (4 * rows, 65536 + 128 * rows),
                )
        for rows, scalar_type, reason in (
            (-1, 1, "NUMERIC_RANK_ROW_LIMIT"),
            (MAX_ROWS + 1, 2, "NUMERIC_RANK_ROW_LIMIT"),
            ((1 << 63) - 1, 2, "NUMERIC_RANK_ROW_LIMIT"),
            (0, 3, "NUMERIC_RANK_UNSUPPORTED_TYPE"),
        ):
            owned, build = ctypes.c_int64(99), ctypes.c_int64(99)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_numeric_order_rank_estimate(
                rows, scalar_type, ctypes.byref(owned), ctypes.byref(build),
                error, len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(error.value.decode(), reason)
            self.assertEqual((owned.value, build.value), (0, 0))
        self.library.tqex_numeric_order_rank_destroy(None)

    def _run_metadata_and_selection(self, device):
        for scalar_type, bits in ((1, 32), (2, 64)):
            lower, upper = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            for values, validity in (
                ([upper, lower, -7, upper, 0, lower], [1, 1, 1, 1, 0, 0]),
                ([upper, lower, upper], [0, 0, 0]),
                ([], []),
            ):
                with self.subTest(device=device, scalar_type=scalar_type, values=values):
                    batch = self.create_batch(len(values), device)
                    rank = None
                    try:
                        slot = self.add_column(batch, scalar_type, values, validity)
                        # Deliberately build under an empty selection. Rank
                        # cardinality must nevertheless cover all valid input.
                        mask_slot = self.add_column(batch, 5, [0] * len(values))
                        status, detail = self.intersect_bool_selection(batch, mask_slot)
                        self.assertEqual(status, 0, detail)
                        owned, build = self._estimate(len(values), scalar_type)
                        rank = self._create_rank(batch, slot, owned, build)
                        metadata = self._metadata(rank)
                        self.assertEqual(self.export_selection(batch), [])
                        expected = len({v for v, valid in zip(values, validity) if valid})
                        self.assertEqual(metadata.cardinality, expected)
                        self.assertEqual(metadata.row_count, len(values))
                        self.assertEqual(metadata.source_scalar_type, scalar_type)
                        self.assertEqual(metadata.device_index, device)
                        self.assertEqual(metadata.owned_tensor_bytes, owned)
                        self.assertEqual(metadata.source_logical_bytes, len(values) * (bits // 8 + 1))
                        self.assertEqual(metadata.build_estimated_tensor_bytes, build)
                        self.assertEqual(
                            (metadata.struct_size, metadata.abi_version,
                             metadata.semantics, metadata.reserved),
                            (64, 1, 1, 0),
                        )
                        self.assertEqual(self._matches(rank, batch, slot), 1)
                        # Handle owns source tensors after batch destruction.
                        self.library.tqex_batch_destroy(batch)
                        batch = None
                        self.assertEqual(self._metadata(rank).cardinality, expected)
                    finally:
                        if rank:
                            self.library.tqex_numeric_order_rank_destroy(rank)
                        if batch:
                            self.library.tqex_batch_destroy(batch)

    def test_metadata_extrema_nulls_empty_and_selection_cpu(self):
        self._run_metadata_and_selection(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_metadata_extrema_nulls_empty_and_selection_cuda(self):
        self._run_metadata_and_selection(0)

    def _run_source_identity(self, device):
        for values, validity in (([9, -4, 9], [1, 0, 1]), ([], [])):
            source = self.create_batch(len(values), device)
            alias = self.create_batch(len(values), device)
            clone = self.create_batch(len(values), device)
            page = rank = None
            try:
                slot = self.add_column(source, 2, values, validity)
                owned, build = self._estimate(len(values), 2)
                rank = self._create_rank(source, slot, owned, build)
                page = self.capture_page(source, slot)
                # Different numeric slot, same immutable tensor pair.
                self.add_column(alias, 1, [0] * len(values))
                alias_slot = self.attach_page(alias, page)
                clone_slot = self.add_column(clone, 2, values, validity)
                self.assertEqual(self._matches(rank, alias, alias_slot), 1)
                self.assertEqual(self._matches(rank, clone, clone_slot), 0)
                self.library.tqex_batch_destroy(source)
                source = None
                self.library.tqex_column_page_destroy(page)
                page = None
                self.assertEqual(self._matches(rank, alias, alias_slot), 1)
                # Destroying the rank cannot invalidate the aliased input.
                self.library.tqex_numeric_order_rank_destroy(rank)
                rank = self._create_rank(alias, alias_slot, owned, build)
                self.assertEqual(self._matches(rank, alias, alias_slot), 1)
            finally:
                if rank:
                    self.library.tqex_numeric_order_rank_destroy(rank)
                if page:
                    self.library.tqex_column_page_destroy(page)
                if source:
                    self.library.tqex_batch_destroy(source)
                self.library.tqex_batch_destroy(alias)
                self.library.tqex_batch_destroy(clone)

    def test_identity_page_alias_and_source_lifetime_cpu(self):
        self._run_source_identity(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_identity_page_alias_and_source_lifetime_cuda(self):
        self._run_source_identity(0)

    def test_budget_preflight_exact_thresholds_and_invalid_outputs_cpu(self):
        batch = self.create_batch(3)
        rank = None
        try:
            slot = self.add_column(batch, 2, [3, 1, 3])
            owned, build = self._estimate(3, 2)
            for resident_limit, build_limit, reason in (
                (owned - 1, build, "NUMERIC_RANK_RESIDENT_BUDGET"),
                (owned, build - 1, "NUMERIC_RANK_BUILD_BUDGET"),
                (-1, build, "NUMERIC_RANK_RESIDENT_BUDGET"),
                (owned, -1, "NUMERIC_RANK_BUILD_BUDGET"),
            ):
                rejected = ctypes.c_void_p(1234)
                error = ctypes.create_string_buffer(ERROR_CAPACITY)
                status = self.library.tqex_numeric_order_rank_create(
                    batch, slot, resident_limit, build_limit,
                    ctypes.byref(rejected), error, len(error),
                )
                self.assertNotEqual(status, 0)
                self.assertIsNone(rejected.value)
                self.assertEqual(error.value.decode(), reason)
                self.assertEqual(self.export_selection(batch), [0, 1, 2])
            rank = self._create_rank(batch, slot, owned, build)
            metadata = NumericRankMetadata()
            metadata.struct_size = 1234
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_numeric_order_rank_get_metadata(
                rank, ctypes.byref(metadata), ctypes.sizeof(metadata) - 1,
                error, len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(metadata.struct_size, 1234)
            matches = ctypes.c_int32(99)
            status = self.library.tqex_numeric_order_rank_matches_batch(
                rank, batch, 999, ctypes.byref(matches), error, len(error)
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(matches.value, 0)
            float_slot = self.add_column(batch, 4, [1., 2., 3.])
            rejected = ctypes.c_void_p(1234)
            status = self.library.tqex_numeric_order_rank_create(
                batch, float_slot, owned, build, ctypes.byref(rejected),
                error, len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIsNone(rejected.value)
            self.assertEqual(error.value.decode(), "NUMERIC_RANK_UNSUPPORTED_TYPE")
        finally:
            if rank:
                self.library.tqex_numeric_order_rank_destroy(rank)
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_device_mismatch_is_not_identity(self):
        cpu = self.create_batch(2, -1)
        cuda = self.create_batch(2, 0)
        rank = None
        try:
            cpu_slot = self.add_column(cpu, 2, [3, -7])
            cuda_slot = self.add_column(cuda, 2, [3, -7])
            rank = self._create_rank(cpu, cpu_slot, *self._estimate(2, 2))
            self.assertEqual(self._matches(rank, cuda, cuda_slot), 0)
        finally:
            if rank:
                self.library.tqex_numeric_order_rank_destroy(rank)
            self.library.tqex_batch_destroy(cpu)
            self.library.tqex_batch_destroy(cuda)


if __name__ == "__main__":
    unittest.main()
