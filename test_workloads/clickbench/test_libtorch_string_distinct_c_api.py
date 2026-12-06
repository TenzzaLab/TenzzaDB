import ctypes
import os
import subprocess
import tempfile
import unittest
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import include_paths, library_paths


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BATCH_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_batch_c_api.cpp"
FILTER_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_filter_c_api.cpp"
DISTINCT_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_distinct_c_api.cpp"
DISTINCT_HEADER = PROJECT_ROOT / "native" / "include" / "tqex_string_distinct_c_api.h"
ERROR_CAPACITY = 256


class BatchState(ctypes.Structure):
    pass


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


class BatchStrings:
    INT32 = 1
    INT64 = 2
    FLOAT32 = 3
    FLOAT64 = 4
    BOOL = 5
    STRING = 6


class DistinctState(ctypes.Structure):
    pass


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


def _u8_array(values):
    return (ctypes.c_uint8 * len(values))(*values)


def _i32_array(values):
    return (ctypes.c_int32 * len(values))(*values)


def _i64_array(values):
    return (ctypes.c_int64 * len(values))(*values)


def _ptr(value):
    return ctypes.cast(value, ctypes.c_void_p)


def _build_library():
    if os.environ.get("TQEX_LIBTORCH_LIBRARY"):
        library = Path(os.environ["TQEX_LIBTORCH_LIBRARY"]).resolve(strict=True)
        return library.parent, library
    build_dir = Path(tempfile.mkdtemp(prefix="tqex_string_distinct_"))
    output = build_dir / "libtqex_string_distinct_c_api.so"
    torch_include = include_paths()
    torch_lib = library_paths()[0]
    abi_flag = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}"
    libraries = ["-lc10", "-ltorch_cpu", "-ltorch"]
    if torch.version.cuda is not None:
        libraries.extend(["-ltorch_cuda"])
    cmd = [
        os.environ.get("CXX", "c++"),
        "-std=c++17",
        "-O2",
        "-fPIC",
        abi_flag,
        f"-I{DISTINCT_HEADER.parent}",
        *(f"-I{path}" for path in torch_include),
        str(BATCH_SOURCE),
        str(FILTER_SOURCE),
        str(DISTINCT_SOURCE),
        "-shared",
        "-o",
        str(output),
        f"-L{torch_lib}",
        "-Wl,-rpath," + torch_lib,
        *libraries,
    ]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    return build_dir, output


class LibtorchStringDistinctCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._build_dir, cls.library_path = _build_library()
        cls.library = ctypes.CDLL(str(cls.library_path))
        cls.library.tqex_string_distinct_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_string_distinct_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_distinct_backend_available.restype = ctypes.c_int32
        cls.library.tqex_string_distinct_state_create.argtypes = [
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(DistinctState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_distinct_state_create.restype = ctypes.c_int32
        cls.library.tqex_string_distinct_state_update_batch.argtypes = [
            ctypes.POINTER(DistinctState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_distinct_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_string_distinct_state_finalize.argtypes = [
            ctypes.POINTER(DistinctState),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_distinct_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_string_distinct_state_destroy.argtypes = [ctypes.POINTER(DistinctState)]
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

    @classmethod
    def tearDownClass(cls):
        pass

    def backend_available(self, device_index):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        available = self.library.tqex_string_distinct_backend_available(device_index, error, len(error))
        return available == 1, error.value.decode("utf-8", errors="replace")

    def create_batch(self, row_count, device_index=-1):
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(row_count, device_index, ctypes.byref(batch), error, len(error))
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return batch

    def add_int_column(self, batch, values, validity=None):
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        validity_ptr = ctypes.cast(validity, ctypes.POINTER(ctypes.c_uint8)) if validity is not None else None
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(values, ctypes.c_void_p),
            BatchStrings.INT64,
            validity_ptr,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return slot.value

    def add_string_column(self, batch, strings, validity=None, dictionary_codes=None):
        offsets = [0]
        flat = bytearray()
        for value in strings:
            flat.extend(value)
            offsets.append(len(flat))
        offsets_arr = _i64_array(offsets)
        bytes_arr = _u8_array(flat)
        validity_arr = _u8_array(validity) if validity is not None else None
        codes_arr = _i32_array(dictionary_codes) if dictionary_codes is not None else None
        slot = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_add_string_column(
            batch,
            ctypes.cast(offsets_arr, ctypes.POINTER(ctypes.c_int64)),
            ctypes.cast(bytes_arr, ctypes.POINTER(ctypes.c_uint8)),
            len(flat),
            ctypes.cast(validity_arr, ctypes.POINTER(ctypes.c_uint8)) if validity_arr is not None else None,
            ctypes.cast(codes_arr, ctypes.POINTER(ctypes.c_int32)) if codes_arr is not None else None,
            ctypes.byref(slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return slot.value, offsets_arr, bytes_arr, validity_arr, codes_arr

    def create_filter(self, clauses, device_index=-1):
        clause_array = (FilterClause * len(clauses))(*clauses)
        filter_state = ctypes.c_void_p()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_create(
            clause_array,
            len(clauses),
            0,
            device_index,
            ctypes.byref(filter_state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return filter_state

    def attach_dictionary_domain(
        self, batch, string_slot, codes, domain_id, cardinality
    ):
        codes_arr = _i32_array(codes)
        domain = DictionaryDomain(domain_id, cardinality, 2)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_attach_dictionary_domain(
            batch,
            string_slot,
            codes_arr,
            len(codes),
            ctypes.byref(domain),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return codes_arr

    def apply_filter(self, filter_state, batch, column_slots):
        slot_array = (ctypes.c_int32 * len(column_slots))(*column_slots)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_filter_state_evaluate_batch(
            filter_state, batch, slot_array, len(column_slots), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))

    def create_state(self, device_index=-1):
        state = ctypes.POINTER(DistinctState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_distinct_state_create(
            device_index, ctypes.byref(state), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode("utf-8", errors="replace"))
        return state

    def update_state(self, state, batch, slot):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_distinct_state_update_batch(
            state, batch, slot, error, len(error)
        )
        return status, error.value.decode("utf-8", errors="replace")

    def finalize_state(self, state):
        count = ctypes.c_int64()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_distinct_state_finalize(
            state, ctypes.byref(count), error, len(error)
        )
        return status, count.value, error.value.decode("utf-8", errors="replace")

    def test_version_and_cpu_backend_health(self):
        self.assertEqual(self.library.tqex_string_distinct_c_api_version(), 1)
        available, error = self.backend_available(-1)
        self.assertTrue(available, error)

    def test_selection_validity_utf8_and_cross_morsel_exact_count(self):
        batch1 = self.create_batch(5)
        try:
            ids1 = (ctypes.c_int64 * 5)(10, 11, 12, 13, 14)
            id_slot1 = self.add_int_column(batch1, ids1)
            strings1 = [b"alpha", b"beta", b"alpha", "é".encode("utf-8"), b""]
            validity1 = [1, 1, 1, 1, 0]
            dict_codes1 = [3, 7, 3, 9, 0]
            str_slot1, *_ = self.add_string_column(batch1, strings1, validity=validity1, dictionary_codes=dict_codes1)

            batch2 = self.create_batch(4)
            try:
                ids2 = (ctypes.c_int64 * 4)(20, 21, 22, 23)
                id_slot2 = self.add_int_column(batch2, ids2)
                strings2 = [b"beta", b"gamma", "é".encode("utf-8"), b""]
                validity2 = [1, 1, 1, 1]
                dict_codes2 = [7, 8, 9, 10]
                str_slot2, *_ = self.add_string_column(batch2, strings2, validity=validity2, dictionary_codes=dict_codes2)

                gt_11 = ctypes.c_int64(11)
                clause = FilterClause(
                    kind=1,
                    column_index=0,
                    compare_kind=5,
                    scalar_type=2,
                    scalar_value=_ptr(ctypes.pointer(gt_11)),
                    in_values=None,
                    in_value_count=0,
                    left_index=-1,
                    right_index=-1,
                )
                filter_state = self.create_filter([clause])
                try:
                    self.apply_filter(filter_state, batch1, [id_slot1])
                    self.apply_filter(filter_state, batch2, [id_slot2])
                finally:
                    self.library.tqex_filter_state_destroy(filter_state)

                state = self.create_state()
                try:
                    status, error = self.update_state(state, batch1, str_slot1)
                    self.assertEqual(status, 0, error)
                    status, error = self.update_state(state, batch2, str_slot2)
                    self.assertEqual(status, 0, error)
                    status, count, error = self.finalize_state(state)
                    self.assertEqual(status, 0, error)
                    self.assertEqual(count, 5)
                finally:
                    self.library.tqex_string_distinct_state_destroy(state)
            finally:
                self.library.tqex_batch_destroy(batch2)
        finally:
            self.library.tqex_batch_destroy(batch1)

    def test_authoritative_codes_are_exact_across_morsels(self):
        state = self.create_state()
        batches = []
        keepalive = []
        try:
            cases = (
                ([b"", b"alpha", b"alpha", b"null"], [1, 1, 1, 0], [0, 1, 1, 0]),
                ([b"beta", b"", b"gamma", b"beta"], [1, 1, 1, 1], [2, 0, 3, 2]),
            )
            for strings, validity, codes in cases:
                batch = self.create_batch(len(strings))
                batches.append(batch)
                slot, *_ = self.add_string_column(batch, strings, validity=validity)
                keepalive.append(
                    self.attach_dictionary_domain(batch, slot, codes, 77, 4)
                )
                status, error = self.update_state(state, batch, slot)
                self.assertEqual(status, 0, error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 4)
        finally:
            self.library.tqex_string_distinct_state_destroy(state)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)

    def test_authoritative_domain_mismatch_fails_closed(self):
        state = self.create_state()
        batches = []
        keepalive = []
        try:
            for domain_id in (91, 92):
                batch = self.create_batch(2)
                batches.append(batch)
                slot, *_ = self.add_string_column(batch, [b"a", b"b"])
                keepalive.append(
                    self.attach_dictionary_domain(batch, slot, [0, 1], domain_id, 2)
                )
                status, error = self.update_state(state, batch, slot)
                if domain_id == 91:
                    self.assertEqual(status, 0, error)
                else:
                    self.assertNotEqual(status, 0)
                    self.assertIn("domain mismatch", error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 2)
        finally:
            self.library.tqex_string_distinct_state_destroy(state)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)

    def test_raw_mode_ignores_later_authoritative_sidecar(self):
        state = self.create_state()
        raw = self.create_batch(1)
        coded = self.create_batch(1)
        try:
            raw_slot, *_ = self.add_string_column(raw, [b"raw"])
            status, error = self.update_state(state, raw, raw_slot)
            self.assertEqual(status, 0, error)
            coded_slot, *_ = self.add_string_column(coded, [b"coded"])
            codes = self.attach_dictionary_domain(coded, coded_slot, [0], 101, 1)
            self.assertIsNotNone(codes)
            status, error = self.update_state(state, coded, coded_slot)
            self.assertEqual(status, 0, error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 2)
        finally:
            self.library.tqex_batch_destroy(coded)
            self.library.tqex_batch_destroy(raw)
            self.library.tqex_string_distinct_state_destroy(state)

    def test_malformed_first_authoritative_batch_leaves_state_unbound(self):
        state = self.create_state()
        malformed = self.create_batch(1)
        retry = self.create_batch(1)
        try:
            malformed_slot, *_ = self.add_string_column(malformed, [b"bad"])
            malformed_codes = self.attach_dictionary_domain(
                malformed, malformed_slot, [0], 201, 16 * 1024 * 1024 + 1
            )
            self.assertIsNotNone(malformed_codes)
            status, error = self.update_state(state, malformed, malformed_slot)
            self.assertNotEqual(status, 0)
            self.assertIn("cardinality", error)

            retry_slot, *_ = self.add_string_column(retry, [b"good"])
            retry_codes = self.attach_dictionary_domain(
                retry, retry_slot, [0], 202, 1
            )
            self.assertIsNotNone(retry_codes)
            status, error = self.update_state(state, retry, retry_slot)
            self.assertEqual(status, 0, error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 1)
        finally:
            self.library.tqex_batch_destroy(retry)
            self.library.tqex_batch_destroy(malformed)
            self.library.tqex_string_distinct_state_destroy(state)

    def test_authoritative_cardinality_cap_and_cap_plus_one(self):
        cap = 16 * 1024 * 1024
        for cardinality, succeeds in ((cap, True), (cap + 1, False)):
            with self.subTest(cardinality=cardinality):
                state = self.create_state()
                batch = self.create_batch(1)
                try:
                    slot, *_ = self.add_string_column(batch, [b"value"])
                    codes = self.attach_dictionary_domain(
                        batch, slot, [0], 909, cardinality
                    )
                    self.assertIsNotNone(codes)
                    status, error = self.update_state(state, batch, slot)
                    if succeeds:
                        self.assertEqual(status, 0, error)
                        status, count, error = self.finalize_state(state)
                        self.assertEqual(status, 0, error)
                        self.assertEqual(count, 1)
                    else:
                        self.assertNotEqual(status, 0)
                        self.assertIn("cardinality", error)
                finally:
                    self.library.tqex_batch_destroy(batch)
                    self.library.tqex_string_distinct_state_destroy(state)

    def test_authoritative_source_contract_uses_codes_without_raw_tcr(self):
        source = DISTINCT_SOURCE.read_text(encoding="utf-8")
        self.assertIn("TqexQueryDictionaryDomain", source)
        self.assertIn("dictionary_seen", source)
        self.assertIn("BindDictionaryMode", source)
        self.assertIn("kMaxAuthoritativeDictionaryCardinality", source)
        self.assertIn("kMaxDictionaryLivePayloadBytes", source)
        self.assertIn("at::count_nonzero(state->dictionary_seen)", source)
        self.assertIn("authoritative string DISTINCT dictionary metadata is invalid", source)
        update = source[
            source.index(
                'extern "C" int32_t tqex_string_distinct_state_update_batch'
            ) : source.index(
                'extern "C" int32_t tqex_string_distinct_state_finalize'
            )
        ]
        self.assertLess(update.index("BindDictionaryMode"), update.index("BuildRunFromSelection"))

    def test_invalid_slot_is_rejected(self):
        batch = self.create_batch(2)
        try:
            ints = (ctypes.c_int64 * 2)(1, 2)
            slot = self.add_int_column(batch, ints)
            state = self.create_state()
            try:
                status, error = self.update_state(state, batch, slot)
                self.assertNotEqual(status, 0)
                self.assertIn("string column", error)
            finally:
                self.library.tqex_string_distinct_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_forced_fingerprint_collision_resolves_by_bytes(self):
        batch = self.create_batch(5)
        try:
            ints = (ctypes.c_int64 * 5)(1, 2, 3, 4, 5)
            id_slot = self.add_int_column(batch, ints)
            strings = [
                b"prefix1AAAAAsuffix1",
                b"prefix1BBBBBsuffix1",
                b"prefix1AAAAAsuffix1",
                b"prefix1BBBBBsuffix1",
                b"prefix1AAAAAsuffix1",
            ]
            validity = [1, 1, 1, 1, 0]
            str_slot, *_ = self.add_string_column(batch, strings, validity=validity)
            state = self.create_state()
            try:
                status, error = self.update_state(state, batch, str_slot)
                self.assertEqual(status, 0, error)
                status, count, error = self.finalize_state(state)
                self.assertEqual(status, 0, error)
                self.assertEqual(count, 2)
            finally:
                self.library.tqex_string_distinct_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    def test_non_power_of_two_morsels_keep_cross_batch_duplicates_exact(self):
        state = self.create_state()
        batches = []
        sizes = [3001, 4099, 5003]
        expected = 1
        try:
            for batch_index, row_count in enumerate(sizes):
                batch = self.create_batch(row_count)
                batches.append(batch)
                ints = (ctypes.c_int64 * row_count)(*range(batch_index * row_count, (batch_index + 1) * row_count))
                self.add_int_column(batch, ints)
                strings = [b"shared-across-batches"]
                strings.extend(
                    f"batch-{batch_index:02d}-row-{row_index:05d}".encode("utf-8")
                    for row_index in range(row_count - 1)
                )
                expected += row_count - 1
                str_slot, *_ = self.add_string_column(batch, strings)
                status, error = self.update_state(state, batch, str_slot)
                self.assertEqual(status, 0, error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, expected)
        finally:
            self.library.tqex_string_distinct_state_destroy(state)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)

    def test_large_repeated_batches_remain_exact(self):
        state = self.create_state()
        batches = []
        try:
            for batch_index in range(4):
                batch = self.create_batch(4096)
                batches.append(batch)
                ints = (ctypes.c_int64 * 4096)(*([batch_index + 1] * 4096))
                self.add_int_column(batch, ints)
                repeated = [b"repeat-value-0001"] * 4096
                str_slot, *_ = self.add_string_column(batch, repeated)
                status, error = self.update_state(state, batch, str_slot)
                self.assertEqual(status, 0, error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, 1)
        finally:
            self.library.tqex_string_distinct_state_destroy(state)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)

    def test_large_unique_batches_hit_lsm_path_and_finish_quickly(self):
        state = self.create_state()
        batches = []
        expected = 0
        start = time.perf_counter()
        try:
            for batch_index in range(6):
                row_count = 8192
                batch = self.create_batch(row_count)
                batches.append(batch)
                ints = (ctypes.c_int64 * row_count)(*range(batch_index * row_count, (batch_index + 1) * row_count))
                self.add_int_column(batch, ints)
                strings = [
                    f"row-{batch_index:02d}-{row_index:05d}-tail".encode("utf-8")
                    for row_index in range(row_count)
                ]
                expected += len(strings)
                str_slot, *_ = self.add_string_column(batch, strings)
                status, error = self.update_state(state, batch, str_slot)
                self.assertEqual(status, 0, error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, expected)
        finally:
            elapsed = time.perf_counter() - start
            self.library.tqex_string_distinct_state_destroy(state)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
        self.assertLess(elapsed, 30.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_many_unique_batches_finish_without_quadratic_spike(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        state = self.create_state(device_index=0)
        batches = []
        expected = 0
        start = time.perf_counter()
        try:
            for batch_index in range(4):
                row_count = 16384
                batch = self.create_batch(row_count, device_index=0)
                batches.append(batch)
                ints = (ctypes.c_int64 * row_count)(*range(batch_index * row_count, (batch_index + 1) * row_count))
                self.add_int_column(batch, ints)
                strings = [
                    f"cuda-unique-{batch_index:02d}-{row_index:05d}-payload".encode("utf-8")
                    for row_index in range(row_count)
                ]
                expected += len(strings)
                str_slot, *_ = self.add_string_column(batch, strings)
                status, error = self.update_state(state, batch, str_slot)
                self.assertEqual(status, 0, error)
            status, count, error = self.finalize_state(state)
            self.assertEqual(status, 0, error)
            self.assertEqual(count, expected)
        finally:
            elapsed = time.perf_counter() - start
            self.library.tqex_string_distinct_state_destroy(state)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
        self.assertLess(elapsed, 25.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_gpu_raw_primary_collisions_and_nulls_across_batches(self):
        # Cancel the first 64-bit word's contribution with the second word:
        # all keys have the same ROCm primary fingerprint but different bytes.
        mask, base = (1 << 64) - 1, 0x9e3779b185ebca87
        collisions = [i.to_bytes(8, 'little') + ((((16 * base) ^ i) * base) & mask).to_bytes(8, 'little')
                      for i in range(193)]
        state = self.create_state(device_index=0)
        expected = set()
        try:
            # Exercise both successful colliding probes and the 128-probe full-run retry.
            for values in ([], [None] * 23, [b''] * 91, collisions[:90], collisions, list(reversed(collisions)),
                           [b'', None, b'a', b'a\0', b'a\0b', '搜索'.encode(), *collisions[::2]]):
                if values:
                    batch = self.create_batch(len(values), device_index=0)
                    try:
                        slot, *_ = self.add_string_column(batch, [v or b'' for v in values],
                                                          validity=[v is not None for v in values])
                        status, error = self.update_state(state, batch, slot)
                        self.assertEqual(status, 0, error)
                    finally:
                        self.library.tqex_batch_destroy(batch)
                expected.update(v for v in values if v is not None)
                status, count, error = self.finalize_state(state)
                self.assertEqual(status, 0, error)
                self.assertEqual(count, len(expected))
        finally:
            self.library.tqex_string_distinct_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_backend_matches_cpu(self):
        available, error = self.backend_available(0)
        self.assertTrue(available, error)
        batch = self.create_batch(4, device_index=0)
        try:
            ids = (ctypes.c_int64 * 4)(1, 2, 3, 4)
            id_slot = self.add_int_column(batch, ids)
            strings = [b"one", b"two", b"one", "é".encode("utf-8")]
            validity = [1, 1, 1, 1]
            str_slot, *_ = self.add_string_column(batch, strings, validity=validity)
            gt_1 = ctypes.c_int64(1)
            clause = FilterClause(
                kind=1,
                column_index=0,
                compare_kind=5,
                scalar_type=2,
                scalar_value=_ptr(ctypes.pointer(gt_1)),
                in_values=None,
                in_value_count=0,
                left_index=-1,
                right_index=-1,
            )
            filter_state = self.create_filter([clause], device_index=0)
            try:
                self.apply_filter(filter_state, batch, [id_slot])
            finally:
                self.library.tqex_filter_state_destroy(filter_state)
            state = self.create_state(device_index=0)
            try:
                status, error = self.update_state(state, batch, str_slot)
                self.assertEqual(status, 0, error)
                status, count, error = self.finalize_state(state)
                self.assertEqual(status, 0, error)
                self.assertEqual(count, 3)
            finally:
                self.library.tqex_string_distinct_state_destroy(state)
        finally:
            self.library.tqex_batch_destroy(batch)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_authoritative_dictionary_matches_cpu(self):
        def run(device_index):
            state = self.create_state(device_index=device_index)
            batches = []
            keepalive = []
            try:
                for strings, codes in (
                    ([b"", b"alpha", b"alpha"], [0, 1, 1]),
                    ([b"beta", b"", b"gamma"], [2, 0, 3]),
                ):
                    batch = self.create_batch(len(strings), device_index=device_index)
                    batches.append(batch)
                    slot, *_ = self.add_string_column(batch, strings)
                    keepalive.append(
                        self.attach_dictionary_domain(batch, slot, codes, 707, 4)
                    )
                    status, error = self.update_state(state, batch, slot)
                    self.assertEqual(status, 0, error)
                return self.finalize_state(state)
            finally:
                self.library.tqex_string_distinct_state_destroy(state)
                for batch in batches:
                    self.library.tqex_batch_destroy(batch)

        self.assertEqual(run(0), run(-1))


if __name__ == "__main__":
    unittest.main()
