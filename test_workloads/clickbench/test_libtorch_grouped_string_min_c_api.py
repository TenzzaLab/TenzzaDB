import ctypes
import os
import random
import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_grouped_string_min_c_api.cpp"
LIBTORCH_LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBTORCH_LIBRARY_NAME
ERROR_CAPACITY = 256


class BatchState(ctypes.Structure):
    pass


class StringMinState(ctypes.Structure):
    pass


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class FilterClause(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("column_index", ctypes.c_int32),
        ("compare_kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("scalar_value", ctypes.c_void_p),
        ("in_values", ctypes.c_void_p),
        ("in_value_count", ctypes.c_int64),
        ("left_index", ctypes.c_int32),
        ("right_index", ctypes.c_int32),
    ]


def _u8_array(values):
    return (ctypes.c_uint8 * len(values))(*values)


def _i64_array(values):
    return (ctypes.c_int64 * len(values))(*values)


def _i32_array(values):
    return (ctypes.c_int32 * len(values))(*values)


class GroupedStringMinCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library_path = cls._resolve_library()
        cls.library = ctypes.CDLL(str(cls.library_path))

        if not hasattr(cls.library, "tqex_grouped_string_min_c_api_version"):
            raise AssertionError(
                "built LibTorch shared library is missing grouped string MIN ABI"
            )

        cls.library.tqex_grouped_string_min_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_grouped_string_min_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_string_min_backend_available.restype = ctypes.c_int32
        cls.library.tqex_grouped_string_min_state_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(StringMinState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_string_min_state_create.restype = ctypes.c_int32
        cls.library.tqex_grouped_string_min_state_reserve.argtypes = [
            ctypes.POINTER(StringMinState),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_string_min_state_reserve.restype = ctypes.c_int32
        cls.library.tqex_grouped_string_min_state_update_batch.argtypes = [
            ctypes.POINTER(StringMinState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_string_min_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_grouped_string_min_state_finalize_selected.argtypes = [
            ctypes.POINTER(StringMinState),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_grouped_string_min_state_finalize_selected.restype = ctypes.c_int32
        cls.library.tqex_grouped_string_min_state_destroy.argtypes = [
            ctypes.POINTER(StringMinState)
        ]

        cls.library.tqex_batch_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_create.restype = ctypes.c_int32
        cls.library.tqex_batch_add_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_add_column.restype = ctypes.c_int32
        cls.library.tqex_batch_add_string_column.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_add_string_column.restype = ctypes.c_int32
        cls.library.tqex_batch_attach_dictionary_domain.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]
        cls.library.tqex_filter_state_create.argtypes = [
            ctypes.POINTER(FilterClause),
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_create.restype = ctypes.c_int32
        cls.library.tqex_filter_state_evaluate_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(BatchState),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_filter_state_evaluate_batch.restype = ctypes.c_int32
        cls.library.tqex_filter_state_destroy.argtypes = [ctypes.c_void_p]

    @staticmethod
    def _resolve_library() -> Path:
        configured = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        path = (
            Path(configured).expanduser().resolve()
            if configured
            else DEFAULT_LIBRARY.resolve()
        )
        if not path.is_file():
            raise unittest.SkipTest("LibTorch shared library has not been built")
        return path

    def _backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_grouped_string_min_backend_available(
            device_index, error, len(error)
        )
        return available == 1, error.value.decode("utf-8", errors="replace")

    def _create_state(self, max_groups, device_index=-1):
        state = ctypes.POINTER(StringMinState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_string_min_state_create(
            max_groups,
            device_index,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return state

    def _reserve(self, state, active_groups):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_grouped_string_min_state_reserve(
            state, active_groups, error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

    def _create_batch(self, row_count, device_index):
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return batch

    def _update(
        self,
        state,
        groups,
        strings,
        validity=None,
        device_index=-1,
        expect_success=True,
        selection_group=None,
        dictionary_codes=None,
        domain_id=1,
        domain_cardinality=None,
    ):
        self.assertEqual(len(groups), len(strings))
        batch = self._create_batch(len(groups), device_index)
        try:
            groups_buffer = _i64_array(groups)
            group_slot = ctypes.c_int32(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_batch_add_column(
                batch,
                ctypes.cast(groups_buffer, ctypes.c_void_p),
                2,
                None,
                ctypes.byref(group_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

            offsets = [0]
            flat = bytearray()
            for value in strings:
                flat.extend(value)
                offsets.append(len(flat))
            offsets_buffer = _i64_array(offsets)
            bytes_buffer = _u8_array(flat) if flat else None
            validity_buffer = _u8_array(validity) if validity is not None else None
            string_slot = ctypes.c_int32(-1)
            status = self.library.tqex_batch_add_string_column(
                batch,
                offsets_buffer,
                bytes_buffer,
                len(flat),
                validity_buffer,
                None,
                ctypes.byref(string_slot),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
            if dictionary_codes is not None:
                self.assertEqual(len(dictionary_codes), len(strings))
                code_buffer = _i32_array(dictionary_codes)
                cardinality = (
                    domain_cardinality
                    if domain_cardinality is not None
                    else max(dictionary_codes, default=-1) + 1
                )
                domain = DictionaryDomain(domain_id, cardinality, 2)
                status = self.library.tqex_batch_attach_dictionary_domain(
                    batch,
                    string_slot.value,
                    code_buffer,
                    len(dictionary_codes),
                    ctypes.byref(domain),
                    error,
                    len(error),
                )
                self.assertEqual(
                    status, 0, error.value.decode("utf-8", errors="replace")
                )
            if selection_group is not None:
                scalar = ctypes.c_int64(selection_group)
                clause = FilterClause(
                    kind=1,
                    column_index=0,
                    compare_kind=1,
                    scalar_type=2,
                    scalar_value=ctypes.cast(
                        ctypes.byref(scalar), ctypes.c_void_p
                    ),
                    in_values=None,
                    in_value_count=0,
                    left_index=-1,
                    right_index=-1,
                )
                filter_state = ctypes.c_void_p()
                status = self.library.tqex_filter_state_create(
                    ctypes.byref(clause),
                    1,
                    0,
                    device_index,
                    ctypes.byref(filter_state),
                    error,
                    len(error),
                )
                self.assertEqual(
                    status, 0, error.value.decode("utf-8", errors="replace")
                )
                try:
                    slots = (ctypes.c_int32 * 1)(group_slot.value)
                    status = self.library.tqex_filter_state_evaluate_batch(
                        filter_state,
                        batch,
                        slots,
                        1,
                        error,
                        len(error),
                    )
                    self.assertEqual(
                        status,
                        0,
                        error.value.decode("utf-8", errors="replace"),
                    )
                finally:
                    self.library.tqex_filter_state_destroy(filter_state)
            status = self.library.tqex_grouped_string_min_state_update_batch(
                state,
                batch,
                group_slot.value,
                string_slot.value,
                error,
                len(error),
            )
            detail = error.value.decode("utf-8", errors="replace")
            if expect_success:
                self.assertEqual(status, 0, detail)
            return status, detail
        finally:
            self.library.tqex_batch_destroy(batch)

    def _finalize(self, state, group_ids):
        group_buffer = _i64_array(group_ids) if group_ids else None
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        required_bytes = ctypes.c_int64(-1)
        status = self.library.tqex_grouped_string_min_state_finalize_selected(
            state,
            group_buffer,
            len(group_ids),
            None,
            0,
            None,
            0,
            None,
            0,
            ctypes.byref(required_bytes),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

        offsets = (ctypes.c_int64 * (len(group_ids) + 1))()
        data = (ctypes.c_uint8 * max(1, required_bytes.value))()
        validity = (ctypes.c_uint8 * max(1, len(group_ids)))()
        written = ctypes.c_int64(-1)
        status = self.library.tqex_grouped_string_min_state_finalize_selected(
            state,
            group_buffer,
            len(group_ids),
            offsets,
            len(offsets),
            data,
            required_bytes.value,
            validity,
            len(group_ids),
            ctypes.byref(written),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        self.assertEqual(written.value, required_bytes.value)
        raw = bytes(data[: written.value])
        values = [raw[offsets[i] : offsets[i + 1]] for i in range(len(group_ids))]
        return values, list(validity[: len(group_ids)])

    def _run_semantics_case(self, device_index):
        state = self._create_state(8, device_index)
        try:
            self._reserve(state, 6)
            self._update(
                state,
                [0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 5],
                [
                    b"zeta",
                    b"beta",
                    b"ignored",
                    b"also-ignored",
                    b"",
                    b"a",
                    b"a\x00z",
                    "雪".encode("utf-8"),
                    "é".encode("utf-8"),
                    b"\xff",
                    b"\xfe\xff",
                ],
                validity=[1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1],
                device_index=device_index,
            )
            self._update(
                state,
                [0, 1, 3, 4],
                [b"alpha", b"nonnull", b"a\x00a", "雪人".encode("utf-8")],
                device_index=device_index,
            )
            return self._finalize(state, [4, 1, 3, 2, 0, 5])
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def _run_long_repeated_representative_case(self, device_index):
        utf8_tail = "雪人".encode("utf-8") * 70
        repeated_winner = b"A" * 64 + b"\x00" + utf8_tail
        later_after_64 = b"A" * 64 + b"\x01" + utf8_tail
        late_prefix = b"B" * 448
        late_winner = late_prefix + b"\x00" + b"z" * 44
        late_loser = late_prefix + b"\xff" + b"a" * 44

        state = self._create_state(4, device_index)
        try:
            self._reserve(state, 4)
            self._update(
                state,
                [0, 0, 1, 1, 2, 3],
                [
                    later_after_64,
                    repeated_winner,
                    late_loser,
                    late_winner,
                    b"ignored-null",
                    b"",
                ],
                validity=[1, 1, 1, 1, 0, 1],
                device_index=device_index,
            )
            # Exercise both an exact long duplicate and a cross-morsel update.
            self._update(
                state,
                [0, 1],
                [repeated_winner, late_winner],
                device_index=device_index,
            )
            return self._finalize(state, [1, 0, 2, 3])
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def _run_dictionary_sidecar_case(self, device_index):
        state = self._create_state(8, device_index)
        try:
            self._reserve(state, 3)
            self._update(
                state,
                [0, 0, 1, 1, 2, 2],
                [b"zeta", b"beta", b"a\x00z", b"a\x00a", b"null", b""],
                validity=[1, 1, 1, 1, 0, 1],
                dictionary_codes=[5, 4, 2, 1, 0, 0],
                domain_id=9001,
                domain_cardinality=7,
                device_index=device_index,
            )
            self._update(
                state,
                [0, 1, 2],
                [b"alpha", b"a\x00z", "雪".encode("utf-8")],
                dictionary_codes=[3, 2, 6],
                domain_id=9001,
                domain_cardinality=7,
                device_index=device_index,
            )
            return self._finalize(state, [2, 0, 1])
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_version_and_cpu_backend(self):
        self.assertEqual(self.library.tqex_grouped_string_min_c_api_version(), 1)
        available, error = self._backend_available(-1)
        self.assertTrue(available, error)

        state = ctypes.POINTER(StringMinState)()
        error_buffer = ctypes.create_string_buffer(ERROR_CAPACITY)
        overflow_groups = (2**63 - 1) // 4 + 1
        status = self.library.tqex_grouped_string_min_state_create(
            overflow_groups,
            -1,
            ctypes.byref(state),
            error_buffer,
            len(error_buffer),
        )
        self.assertNotEqual(status, 0)
        self.assertFalse(bool(state))
        self.assertIn("candidate code payload", error_buffer.value.decode())

    def test_cpu_exact_selected_min_semantics(self):
        values, validity = self._run_semantics_case(-1)
        self.assertEqual(
            values,
            ["é".encode("utf-8"), b"nonnull", b"a\x00a", b"", b"alpha", b"\xfe\xff"],
        )
        self.assertEqual(validity, [1, 1, 1, 1, 1, 1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_matches_cpu(self):
        available, error = self._backend_available(0)
        if not available:
            self.skipTest(error)
        self.assertEqual(self._run_semantics_case(0), self._run_semantics_case(-1))

    def test_cpu_long_repeated_representatives_are_exact(self):
        values, validity = self._run_long_repeated_representative_case(-1)
        utf8_tail = "雪人".encode("utf-8") * 70
        self.assertEqual(
            values,
            [
                b"B" * 448 + b"\x00" + b"z" * 44,
                b"A" * 64 + b"\x00" + utf8_tail,
                b"",
                b"",
            ],
        )
        self.assertEqual(validity, [1, 1, 0, 1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_long_repeated_representatives_match_cpu(self):
        available, error = self._backend_available(0)
        if not available:
            self.skipTest(error)
        self.assertEqual(
            self._run_long_repeated_representative_case(0),
            self._run_long_repeated_representative_case(-1),
        )

    def test_cpu_authoritative_dictionary_sidecar_grouped_min(self):
        self.assertEqual(
            self._run_dictionary_sidecar_case(-1),
            ([b"", b"alpha", b"a\x00a"], [1, 1, 1]),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_authoritative_dictionary_sidecar_matches_cpu(self):
        available, error = self._backend_available(0)
        if not available:
            self.skipTest(error)
        self.assertEqual(
            self._run_dictionary_sidecar_case(0),
            self._run_dictionary_sidecar_case(-1),
        )

    def test_dictionary_state_rejects_domain_change_but_raw_lock_ignores_sidecar(self):
        state = self._create_state(2)
        raw_state = self._create_state(2)
        try:
            self._reserve(state, 1)
            self._update(
                state,
                [0],
                [b"beta"],
                dictionary_codes=[1],
                domain_id=41,
                domain_cardinality=2,
            )
            status, detail = self._update(
                state,
                [0],
                [b"alpha"],
                dictionary_codes=[0],
                domain_id=42,
                domain_cardinality=2,
                expect_success=False,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("domain changed", detail)
            status, detail = self._update(
                state, [0], [b"alpha"], expect_success=False
            )
            self.assertNotEqual(status, 0)
            self.assertIn("cannot consume raw", detail)
            self.assertEqual(self._finalize(state, [0]), ([b"beta"], [1]))

            self._reserve(raw_state, 1)
            self._update(raw_state, [0], [b"beta"])
            status, detail = self._update(
                raw_state,
                [0],
                [b"alpha"],
                dictionary_codes=[0],
                domain_id=41,
                domain_cardinality=2,
            )
            self.assertEqual(status, 0, detail)
            self.assertEqual(
                self._finalize(raw_state, [0]), ([b"alpha"], [1])
            )

        finally:
            self.library.tqex_grouped_string_min_state_destroy(raw_state)
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_null_only_group_exports_null_not_empty(self):
        state = self._create_state(3)
        try:
            self._reserve(state, 3)
            self._update(
                state,
                [0, 0, 1],
                [b"null-a", b"null-b", b""],
                validity=[0, 0, 1],
            )
            values, validity = self._finalize(state, [0, 1, 2])
            self.assertEqual(values, [b"", b"", b""])
            self.assertEqual(validity, [0, 1, 0])
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_dictionary_snapshot_min_owns_selected_decode_after_inputs_destroyed(self):
        from test_workloads.clickbench.test_libtorch_string_transform_c_api import (
            StringTransformCApiTests,
        )
        StringTransformCApiTests.setUpClass()
        helper = StringTransformCApiTests()
        update = self.library.tqex_grouped_string_min_state_update_dictionary_batch
        update.argtypes = [ctypes.POINTER(StringMinState), ctypes.c_void_p,
                           ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                           ctypes.c_char_p, ctypes.c_size_t]
        update.restype = ctypes.c_int32
        for device in (-1, 0):
            if device == 0 and not self._backend_available(0)[0]:
                continue
            with self.subTest(device=device):
                values = [b'z', b'a\x00b', b'long-' * 100, b'ignored', b'long-' * 100]
                batch, string_slot, _ = helper._create_batch(values, [1, 1, 1, 0, 1], device)
                row_slot = helper._add_row_ids(batch, len(values), device)
                dictionary = helper._create_dictionary(batch, row_slot, string_slot, values, device)
                helper._attach_dictionary(dictionary, batch, row_slot, string_slot)
                state = self._create_state(4, device)
                try:
                    self._reserve(state, 4)
                    groups = (ctypes.c_int32 * 5)(0, 0, 1, 1, 2)
                    group_slot = ctypes.c_int32(-1)
                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    self.assertEqual(helper.base.tqex_batch_add_column(
                        batch, ctypes.cast(groups, ctypes.c_void_p), 1, None,
                        ctypes.byref(group_slot), error, len(error)), 0)
                    self.assertEqual(update(state, dictionary, batch,
                        group_slot.value, string_slot, error, len(error)), 0, error.value)
                    ordinary = self.library.tqex_grouped_string_min_state_update_batch
                    self.assertNotEqual(ordinary(state,
                        ctypes.cast(batch, ordinary.argtypes[1]), group_slot.value,
                        string_slot, error, len(error)), 0)
                    self.assertIn(b'snapshot', error.value)
                    self.assertEqual(update(state, dictionary, batch,
                        group_slot.value, string_slot, error, len(error)), 0, error.value)
                    self.assertNotEqual(update(state, None, batch,
                        group_slot.value, string_slot, error, len(error)), 0)
                    # Ordinary updates cannot mutate a snapshot-bound state.
                    status, detail = self._update(state, [0], [b'bad'],
                        dictionary_codes=[0], domain_id=9999,
                        domain_cardinality=1, device_index=device, expect_success=False)
                    self.assertNotEqual(status, 0, detail)
                    helper.base.tqex_string_dictionary_state_destroy(dictionary)
                    dictionary = None
                    helper.base.tqex_batch_destroy(batch)
                    batch = None
                    self.assertEqual(self._finalize(state, [1, 0, 2, 3]),
                        ([b'long-' * 100, b'a\x00b', b'long-' * 100, b''], [1, 1, 1, 0]))
                finally:
                    self.library.tqex_grouped_string_min_state_destroy(state)
                    if dictionary:
                        helper.base.tqex_string_dictionary_state_destroy(dictionary)
                    if batch:
                        helper.base.tqex_batch_destroy(batch)

    def test_dictionary_min_handles_large_codes_and_repeated_winners(self):
        for device in (-1, 0):
            if device == 0 and not self._backend_available(0)[0]:
                continue
            with self.subTest(device=device):
                state = self._create_state(4, device)
                try:
                    self._reserve(state, 4)
                    self._update(
                        state, [0, 0, 1, 1, 2],
                        [b"z", b"a", b"z", b"z", b"ignored"],
                        validity=[1, 1, 1, 1, 0],
                        dictionary_codes=[2**31 - 2, 1, 2**31 - 2, 2**31 - 2, 0],
                        domain_id=9101, domain_cardinality=2**31 - 1,
                        device_index=device,
                    )
                    self._update(
                        state, [0, 1, 1], [b"a", b"b", b"b"],
                        dictionary_codes=[1, 2, 2], domain_id=9101,
                        domain_cardinality=2**31 - 1, device_index=device,
                    )
                    self.assertEqual(self._finalize(state, [0, 1, 2, 3]),
                                     ([b"a", b"b", b"", b""], [1, 1, 0, 0]))
                finally:
                    self.library.tqex_grouped_string_min_state_destroy(state)

    def test_update_honors_existing_batch_selection(self):
        state = self._create_state(2)
        try:
            self._reserve(state, 2)
            self._update(
                state,
                [0, 1],
                [b"must-not-be-seen", b"selected"],
                selection_group=1,
            )
            self.assertEqual(
                self._finalize(state, [0, 1]),
                ([b"", b"selected"], [0, 1]),
            )
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_selected_window_validation_preserves_requested_order(self):
        for device in (-1, 0):
            if device == 0 and not self._backend_available(0)[0]:
                continue
            state = self._create_state(67, device)
            try:
                self._reserve(state, 65)
                self._update(state, [0, 64, 2], [b"a\x00\xff", b"last", b""], device_index=device)
                known = {0: b"a\x00\xff", 64: b"last", 2: b""}
                for n in (64, 65):
                    ids = list(reversed(range(n)))
                    self.assertEqual(self._finalize(state, ids),
                                     ([known.get(i, b"") for i in ids], [int(i in known) for i in ids]))
                    for invalid, reason in ((ids[0], "duplicates"), (-1, "active string MIN range"),
                                            (65, "active string MIN range")):
                        needed = ctypes.c_int64(-1)
                        error = ctypes.create_string_buffer(ERROR_CAPACITY)
                        status = self.library.tqex_grouped_string_min_state_finalize_selected(
                            state, _i64_array(ids[:-1] + [invalid]), n, None, 0, None, 0, None, 0,
                            ctypes.byref(needed), error, len(error))
                        self.assertNotEqual(status, 0)
                        self.assertIn(reason, error.value.decode())
                        self.assertEqual(needed.value, 0)
            finally:
                self.library.tqex_grouped_string_min_state_destroy(state)

    def test_logical_active_range_rejects_physical_spare_capacity(self):
        state = self._create_state(16)
        try:
            self._reserve(state, 1)
            status, detail = self._update(
                state,
                [15],
                [b"outside"],
                expect_success=False,
            )
            self.assertNotEqual(status, 0)
            self.assertIn("active group range", detail)
            self.assertEqual(self._finalize(state, [0]), ([b""], [0]))

            group = _i64_array([15])
            required = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_string_min_state_finalize_selected(
                state,
                group,
                1,
                None,
                0,
                None,
                0,
                None,
                0,
                ctypes.byref(required),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn(
                "active string MIN range",
                error.value.decode("utf-8", errors="replace"),
            )
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_long_common_prefix_and_cross_morsel_candidate(self):
        prefix = b"common-prefix-" * 10
        state = self._create_state(2)
        try:
            self._reserve(state, 1)
            self._update(state, [0, 0], [prefix + b"z", prefix + b"y"])
            self._update(state, [0], [prefix + b"x"])
            self.assertEqual(self._finalize(state, [0]), ([prefix + b"x"], [1]))
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_cross_morsel_min_compares_raw_bytes(self):
        available, error = self._backend_available(0)
        if not available:
            self.skipTest(error)
        prefix = b"p" * 4096
        ids = list(range(8))
        previous = [
            prefix + b"\xff", prefix + b"\xff", b"\x7f", b"\x00same",
            b"x", b"", b"z", b"z",
        ]
        current = [
            prefix, prefix + b"\x00", b"\x80", b"\x00same", b"", b"\x00", b"a", b"a",
        ]
        expected = (
            [prefix, prefix + b"\x00", b"\x7f", b"\x00same", b"", b"", b"z", b""],
            [1, 1, 1, 1, 1, 1, 1, 0],
        )
        for device in (-1, 0):
            with self.subTest(device=device):
                state = self._create_state(len(ids), device)
                try:
                    self._reserve(state, len(ids))
                    self._update(state, ids, previous, [1] * 7 + [0], device_index=device)
                    self._update(state, ids, current, [1] * 6 + [0, 0], device_index=device)
                    self.assertEqual(self._finalize(state, ids), expected)
                finally:
                    self.library.tqex_grouped_string_min_state_destroy(state)

    def test_base257_distinguishes_old_byte_shift_collision(self):
        state = self._create_state(1)
        try:
            self._reserve(state, 1)
            # In the legacy byte-shift/OR word, byte+1 == 256 can spill into
            # the preceding digit: these two values could share a chunk word.
            # Put the lexicographically larger value first to catch that error.
            self._update(state, [0, 0], [b"\xfe\xff", b"\xfe"])
            self.assertEqual(self._finalize(state, [0]), ([b"\xfe"], [1]))
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_skewed_batch_min_matches_bytes_oracle(self):
        available, error = self._backend_available(0)
        if not available:
            self.skipTest(error)
        group_count = 257
        sparse_groups = list(range(2, group_count - 1, 2))
        prefix = b"long-shared\x00\xff" * 20
        rng = random.Random(229)
        expected = [None] * group_count
        state = self._create_state(group_count, 0)
        try:
            self._reserve(state, group_count)
            for batch in range(3):
                rows = [
                    (0, prefix + (i + batch).to_bytes(2, "big"), 1)
                    for i in reversed(range(4096))
                ]
                rows += [
                    (rng.choice(sparse_groups), rng.randbytes(rng.randrange(32)),
                     int(rng.randrange(9) != 0))
                    for _ in range(1500)
                ]
                rows += [(1, b"", 1), (1, b"\x00", 1), (256, b"ignored", 0)]
                if batch != 0:
                    rows.extend([(0, prefix, 1), (0, prefix, 1), (0, b"", 0)])
                    rng.shuffle(rows)
                for group, value, valid in rows:
                    if valid and (expected[group] is None or value < expected[group]):
                        expected[group] = value
                groups, values, validity = zip(*rows)
                self._update(state, groups, values, validity, device_index=0)
                ids = list(reversed(range(group_count)))
                self.assertEqual(
                    self._finalize(state, ids),
                    ([expected[i] or b"" for i in ids],
                     [int(expected[i] is not None) for i in ids]),
                )
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_multiple_states_are_independent(self):
        left = self._create_state(2)
        right = self._create_state(2)
        try:
            self._reserve(left, 2)
            self._reserve(right, 2)
            self._update(left, [0, 1], [b"left-z", b"left-a"])
            self._update(right, [0, 1], [b"right-a", b"right-z"])
            self.assertEqual(self._finalize(left, [1, 0]), ([b"left-a", b"left-z"], [1, 1]))
            self.assertEqual(self._finalize(right, [1, 0]), ([b"right-z", b"right-a"], [1, 1]))
        finally:
            self.library.tqex_grouped_string_min_state_destroy(right)
            self.library.tqex_grouped_string_min_state_destroy(left)

    def test_geometric_arena_compacts_replaced_candidates(self):
        state = self._create_state(1)
        try:
            self._reserve(state, 1)
            expected = None
            for first in range(200, 104, -1):
                expected = bytes([first]) + b"x" * 1023
                self._update(state, [0], [expected])
            self.assertEqual(self._finalize(state, [0]), ([expected], [1]))
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_compaction_handles_empty_and_nonempty_at_same_source_start(self):
        state = self._create_state(11)
        make_value = lambda first: bytes([first]) + b"x" * 1023
        try:
            self._reserve(state, 11)
            self._update(state, [1], [make_value(255)])
            for first in range(254, 191, -1):
                self._update(state, [1], [make_value(first)])
            # new_groups are appended before winning existing groups. The empty
            # candidate and the following non-empty candidate therefore share
            # one source_start exactly when compaction crosses its stale limit.
            self._update(state, [1, 10], [make_value(191), b""])
            self.assertEqual(
                self._finalize(state, [10, 1]),
                ([b"", make_value(191)], [1, 1]),
            )
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_random_cross_morsel_replacement_and_empty_fuzz(self):
        rng = random.Random(20260831)
        group_count = 32
        expected = [None] * group_count
        state = self._create_state(group_count)
        try:
            self._reserve(state, group_count)
            for _ in range(80):
                groups = []
                strings = []
                validity = []
                for _ in range(64):
                    group = rng.randrange(group_count)
                    length = 0 if rng.randrange(5) == 0 else rng.randrange(1, 96)
                    value = rng.randbytes(length)
                    valid = rng.randrange(10) != 0
                    groups.append(group)
                    strings.append(value)
                    validity.append(int(valid))
                    if valid and (expected[group] is None or value < expected[group]):
                        expected[group] = value
                self._update(state, groups, strings, validity=validity)

            values, validity = self._finalize(state, list(range(group_count)))
            self.assertEqual(validity, [int(value is not None) for value in expected])
            self.assertEqual(
                values,
                [b"" if value is None else value for value in expected],
            )
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_large_selected_payload_uses_chunked_pack_path(self):
        string_size = 9 * 1024 * 1024
        first = b"b" + b"x" * (string_size - 1)
        second = b"a" + b"y" * (string_size - 1)
        state = self._create_state(2)
        try:
            self._reserve(state, 2)
            self._update(state, [0, 1], [first, second])
            values, validity = self._finalize(state, [1])
            self.assertEqual(validity, [1])
            self.assertEqual(len(values[0]), string_size)
            self.assertEqual(values[0][0], ord("a"))
            self.assertEqual(values[0][-1], ord("y"))
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_finalize_capacity_error_does_not_partially_write(self):
        state = self._create_state(1)
        try:
            self._reserve(state, 1)
            self._update(state, [0], [b"abc"])
            groups = _i64_array([0])
            offsets = (ctypes.c_int64 * 2)(71, 72)
            data = (ctypes.c_uint8 * 2)(73, 74)
            validity = (ctypes.c_uint8 * 1)(75)
            written = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_grouped_string_min_state_finalize_selected(
                state,
                groups,
                1,
                offsets,
                2,
                data,
                2,
                validity,
                1,
                ctypes.byref(written),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn(
                "capacity is too small",
                error.value.decode("utf-8", errors="replace"),
            )
            self.assertEqual(list(offsets), [71, 72])
            self.assertEqual(list(data), [73, 74])
            self.assertEqual(list(validity), [75])
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)

    def test_reserve_and_update_scale_to_100k_groups(self):
        group_count = 100_000
        state = self._create_state(group_count)
        try:
            self._reserve(state, group_count)
            groups = list(range(group_count))
            strings = [bytes([(group % 251) + 1]) for group in groups]
            self._update(state, groups, strings)
            selected = [99_999, 0, 50_000]
            expected = [strings[group] for group in selected]
            self.assertEqual(self._finalize(state, selected), (expected, [1, 1, 1]))
        finally:
            self.library.tqex_grouped_string_min_state_destroy(state)


class GroupedStringMinSourceGuardTests(unittest.TestCase):
    def test_source_guards_keep_update_resident_and_master_derived(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertIn("kStringRadix = 257", source)
        self.assertIn("kStringRadixBytes = 7", source)
        self.assertIn("kExactCompareByteChunk = 64", source)
        self.assertIn("kExactCompareElementChunk = 1LL << 20", source)
        self.assertIn("SelectGroupedMinimumRows", source)
        self.assertIn("CompactArena", source)
        self.assertIn("EnsureArenaCapacity", source)
        self.assertIn("CopyPackedBytesChunked", source)
        self.assertIn("kPackByteChunk = 1LL << 20", source)
        self.assertIn("UpdateDictionaryResidentState", source)
        self.assertIn("TqexQueryDictionaryDomain", source)
        self.assertIn("TQEX_DICTIONARY_SEMANTICS_GLOBAL_EXACT_BINARY_LEX_V1", source)
        dictionary_region = source.split(
            "void UpdateDictionaryResidentState", 1
        )[1].split("at::Tensor CompareMinimumCandidates", 1)[0]
        self.assertIn("scatter_reduce_", dictionary_region)
        self.assertIn("candidate_codes", dictionary_region)
        self.assertNotIn("SelectGroupedMinimumRows", dictionary_region)
        self.assertNotIn("for (", dictionary_region)
        mode_region = source.split("void UpdateResidentState", 1)[1].split(
            "at::Tensor ValidateSelectedGroups", 1
        )[0]
        self.assertLess(
            mode_region.index("ValidateInputMode"),
            mode_region.index("state->input_mode = desired_mode"),
        )
        self.assertIn("candidate_codes = at::empty", source)
        self.assertIn("codes = at::full", source)
        self.assertIn("CandidateCodesPayloadBytes", source)
        self.assertIn("exactly 4*next bytes", source)
        self.assertNotIn("repeat_interleave", source)
        self.assertIn("Empty VARCHAR is valid payload", source)
        radix_region = source.split("at::Tensor BuildRadixWords", 1)[1].split(
            "at::Tensor RowsEqualRepresentatives", 1
        )[0]
        self.assertNotIn("for (int64_t index", radix_region)
        self.assertIn("radix_weights.reshape", radix_region)
        self.assertIn(".sum(1)", radix_region)
        exact_region = source.split(
            "at::Tensor RowsEqualRepresentatives", 1
        )[1].split("at::Tensor SelectGroupedMinimumRows", 1)[0]
        self.assertIn("kExactCompareByteChunk", exact_region)
        self.assertIn("kExactCompareElementChunk", exact_region)
        self.assertIn(".all(1)", exact_region)
        self.assertNotIn("BuildRadixWords", exact_region)
        finalize_region = source.split(
            'extern "C" int32_t tqex_grouped_string_min_state_finalize_selected',
            1,
        )[1]
        self.assertIn("lengths.sum().item<int64_t>()", finalize_region)
        self.assertLess(
            finalize_region.index("const bool sizing_only"),
            finalize_region.index("auto packed = PackStrings"),
        )
        update_region = source.split(
            'extern "C" int32_t tqex_grouped_string_min_state_update_batch', 1
        )[1].split(
            'extern "C" int32_t tqex_grouped_string_min_state_finalize_selected', 1
        )[0]
        self.assertNotIn("to(at::kCPU)", update_region)
        self.assertNotIn("memcpy", update_region)
        self.assertNotIn("unordered_map", source)


if __name__ == "__main__":
    unittest.main()
