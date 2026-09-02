import ctypes
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_dictionary_c_api.cpp"
TCR_SOURCE = PROJECT_ROOT / "native" / "src" / "tqex_string_tcr_internal.cpp"
LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBRARY_NAME
ERROR_CAPACITY = 256


class BatchState(ctypes.Structure):
    pass


class DictionaryState(ctypes.Structure):
    pass


class SelectedExport(ctypes.Structure):
    pass


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class SelectedView(ctypes.Structure):
    _fields_ = [
        ("offsets", ctypes.POINTER(ctypes.c_int64)),
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
        ("row_count", ctypes.c_int64),
        ("byte_count", ctypes.c_int64),
    ]


def _i64(values):
    return (ctypes.c_int64 * len(values))(*values)


def _i32(values):
    return (ctypes.c_int32 * len(values))(*values)


def _u8(values):
    return (ctypes.c_uint8 * len(values))(*values)


class StringDictionaryCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configured = os.environ.get("TQEX_LIBTORCH_LIBRARY")
        cls.library_path = (
            Path(configured).expanduser().resolve()
            if configured
            else DEFAULT_LIBRARY.resolve()
        )
        if not cls.library_path.is_file():
            raise unittest.SkipTest("LibTorch shared library has not been built")
        cls.library = ctypes.CDLL(str(cls.library_path))
        if not hasattr(cls.library, "tqex_string_dictionary_c_api_version"):
            raise unittest.SkipTest("built library has no string dictionary ABI")

        cls.library.tqex_string_dictionary_c_api_version.restype = ctypes.c_uint32
        cls.library.tqex_string_dictionary_backend_available.argtypes = [
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_backend_available.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_create_bounded.argtypes = [
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(DictionaryState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_create_bounded.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_update_batch.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_update_batch.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_finalize.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.c_int64,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_finalize.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_attach_batch.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_attach_batch.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_estimate_live_payload.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_estimate_live_payload.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_domain_info.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_domain_info.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_export_selected.argtypes = [
            ctypes.POINTER(DictionaryState),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(SelectedExport)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_export_selected.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_selected_export_view.argtypes = [
            ctypes.POINTER(SelectedExport),
            ctypes.POINTER(SelectedView),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_selected_export_view.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_selected_export_destroy.argtypes = [
            ctypes.POINTER(SelectedExport)
        ]
        cls.library.tqex_string_dictionary_state_destroy.argtypes = [
            ctypes.POINTER(DictionaryState)
        ]

        for name in (
            "phase",
            "device_index",
            "row_count",
            "category_count",
            "current_string_bytes",
            "current_live_payload_bytes",
            "peak_live_payload_bytes",
        ):
            function = getattr(cls.library, f"tqex_string_dictionary_state_{name}")
            function.argtypes = [ctypes.POINTER(DictionaryState)]
            function.restype = (
                ctypes.c_int32
                if name in ("phase", "device_index")
                else ctypes.c_int64
            )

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
        cls.library.tqex_batch_query_dictionary_domain.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(DictionaryDomain),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_query_dictionary_domain.restype = ctypes.c_int32
        cls.library.tqex_batch_column_count.argtypes = [
            ctypes.POINTER(BatchState)
        ]
        cls.library.tqex_batch_column_count.restype = ctypes.c_int32
        cls.library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

    def _create_state(
        self,
        *,
        max_rows=64,
        max_unique=64,
        max_bytes=1 << 20,
        max_live=1 << 30,
        device=-1,
        expect_success=True,
    ):
        state = ctypes.POINTER(DictionaryState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_dictionary_state_create_bounded(
            max_rows,
            max_unique,
            max_bytes,
            max_live,
            device,
            ctypes.byref(state),
            error,
            len(error),
        )
        if expect_success:
            self.assertEqual(status, 0, error.value.decode())
            self.assertTrue(bool(state))
        return status, state, error.value.decode()

    def test_four_thread_cap_reuses_initialized_interop_pool(self):
        script = textwrap.dedent(
            f"""
            import ctypes
            import os
            import torch

            torch.set_num_interop_threads(8)
            os.environ["TQEX_MAX_CPU_THREADS"] = "4"
            library = ctypes.CDLL({str(self.library_path)!r})
            create = library.tqex_string_dictionary_state_create_bounded
            create.argtypes = [
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_char_p,
                ctypes.c_size_t,
            ]
            create.restype = ctypes.c_int32
            library.tqex_string_dictionary_state_destroy.argtypes = [
                ctypes.c_void_p
            ]
            state = ctypes.c_void_p()
            error = ctypes.create_string_buffer({ERROR_CAPACITY})
            status = create(
                64,
                64,
                1 << 20,
                1 << 30,
                -1,
                ctypes.byref(state),
                error,
                len(error),
            )
            if status != 0:
                raise SystemExit(error.value.decode())
            try:
                if torch.get_num_threads() != 4:
                    raise SystemExit("intra-op thread cap was not applied")
                if torch.get_num_interop_threads() != 8:
                    raise SystemExit("initialized inter-op pool was reconfigured")
            finally:
                library.tqex_string_dictionary_state_destroy(state)
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            completed.returncode,
            0,
            f"stdout={completed.stdout}\nstderr={completed.stderr}",
        )

    def _create_batch(self, row_ids, strings, validity=None, device=-1):
        self.assertEqual(len(row_ids), len(strings))
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            len(row_ids), device, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        row_buffer = _i64(row_ids)
        row_slot = ctypes.c_int32(-1)
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(row_buffer, ctypes.c_void_p),
            2,
            None,
            ctypes.byref(row_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        offsets = [0]
        flat = bytearray()
        for value in strings:
            flat.extend(value)
            offsets.append(len(flat))
        offset_buffer = _i64(offsets)
        byte_buffer = _u8(flat) if flat else None
        validity_buffer = _u8(validity) if validity is not None else None
        string_slot = ctypes.c_int32(-1)
        status = self.library.tqex_batch_add_string_column(
            batch,
            offset_buffer,
            byte_buffer,
            len(flat),
            validity_buffer,
            None,
            ctypes.byref(string_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return batch, row_slot.value, string_slot.value

    def _create_rowid_batch(self, row_ids, device=-1):
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_create(
            len(row_ids), device, ctypes.byref(batch), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        row_buffer = _i64(row_ids)
        row_slot = ctypes.c_int32(-1)
        status = self.library.tqex_batch_add_column(
            batch,
            ctypes.cast(row_buffer, ctypes.c_void_p),
            2,
            None,
            ctypes.byref(row_slot),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return batch, row_slot.value

    def _update(self, state, batch, row_slot, string_slot, expect_success=True):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_dictionary_state_update_batch(
            state, batch, row_slot, string_slot, error, len(error)
        )
        if expect_success:
            self.assertEqual(status, 0, error.value.decode())
        return status, error.value.decode()

    def _finalize(self, state, expected_rows=None, expect_success=True):
        if expected_rows is None:
            expected_rows = self.library.tqex_string_dictionary_state_row_count(
                state
            )
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_dictionary_state_finalize(
            state, expected_rows, error, len(error)
        )
        if expect_success:
            self.assertEqual(status, 0, error.value.decode())
        return status, error.value.decode()

    def _estimate(self, state, operation, rows=0, string_bytes=0):
        required = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_dictionary_state_estimate_live_payload(
            state,
            operation,
            rows,
            string_bytes,
            ctypes.byref(required),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        self.assertGreaterEqual(required.value, 0)
        return required.value

    def _export(self, state, codes, validity=None, max_bytes=1 << 20):
        code_buffer = _i32(codes) if codes else None
        validity_buffer = _u8(validity) if validity is not None else None
        result = ctypes.POINTER(SelectedExport)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_dictionary_state_export_selected(
            state,
            code_buffer,
            validity_buffer,
            len(codes),
            max_bytes,
            ctypes.byref(result),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        try:
            view = SelectedView()
            status = self.library.tqex_string_dictionary_selected_export_view(
                result, ctypes.byref(view), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            offsets = [view.offsets[index] for index in range(view.row_count + 1)]
            raw = bytes(view.bytes[index] for index in range(view.byte_count))
            values = [
                raw[offsets[index] : offsets[index + 1]]
                for index in range(view.row_count)
            ]
            valid = [view.validity[index] for index in range(view.row_count)]
            return values, valid
        finally:
            self.library.tqex_string_dictionary_selected_export_destroy(result)

    def _build_reference_state(self, device=-1):
        rows = [30, 10, 50, 20, 40, 60, 70, 80]
        values = [
            b"a\x00b",
            b"",
            b"ignored-null",
            b"\xff",
            "雪".encode("utf-8"),
            b"a",
            b"a\x00b",
            b"1234567",
        ]
        validity = [1, 1, 0, 1, 1, 1, 1, 1]
        _, state, _ = self._create_state(device=device)
        batches = []
        for selection in (slice(0, 3), slice(3, None)):
            batch, row_slot, string_slot = self._create_batch(
                rows[selection], values[selection], validity[selection], device=device
            )
            batches.append(batch)
            self._update(state, batch, row_slot, string_slot)
        self._finalize(state)
        return state, batches, rows, values, validity

    def test_version_backend_and_initial_budget(self):
        self.assertEqual(self.library.tqex_string_dictionary_c_api_version(), 1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        self.assertEqual(
            self.library.tqex_string_dictionary_backend_available(
                -1, error, len(error)
            ),
            1,
            error.value.decode(),
        )
        status, state, detail = self._create_state(max_live=7, expect_success=False)
        self.assertNotEqual(status, 0)
        self.assertFalse(bool(state))
        self.assertIn("max_live_payload_bytes", detail)

        domains = []
        for _ in range(2):
            _, empty, _ = self._create_state(max_rows=0, max_unique=0, max_bytes=0)
            try:
                self._finalize(empty, expected_rows=0)
                domain = DictionaryDomain()
                self.assertEqual(
                    self.library.tqex_string_dictionary_state_domain_info(
                        empty, ctypes.byref(domain), error, len(error)
                    ),
                    0,
                    error.value.decode(),
                )
                domains.append(domain.id)
            finally:
                self.library.tqex_string_dictionary_state_destroy(empty)
        self.assertGreater(domains[0], 0)
        self.assertGreater(domains[1], domains[0])

    def test_exact_raw_byte_dictionary_selected_export_and_metrics(self):
        state, batches, _, values, validity = self._build_reference_state()
        try:
            categories = sorted(set(value for value, valid in zip(values, validity) if valid))
            expected = [categories[4], categories[0], categories[2], b""]
            self.assertEqual(
                self._export(state, [4, 0, 2, 0], [1, 1, 1, 0]),
                (expected, [1, 1, 1, 0]),
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_row_count(state), 8
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_category_count(state),
                len(categories),
            )
            self.assertGreater(
                self.library.tqex_string_dictionary_state_current_live_payload_bytes(state),
                0,
            )
            self.assertGreaterEqual(
                self.library.tqex_string_dictionary_state_peak_live_payload_bytes(state),
                self.library.tqex_string_dictionary_state_current_live_payload_bytes(state),
            )
        finally:
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    def test_rowid_attach_sets_authoritative_domain_and_reports_sidecar_bytes(self):
        state, batches, _, _, _ = self._build_reference_state()
        query = None
        try:
            query, row_slot, string_slot = self._create_batch(
                [60, 10, 30, 50],
                [b"a", b"", b"a\x00b", b"null-payload"],
                [1, 1, 1, 0],
            )
            attached = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            required = self._estimate(state, 3, rows=4)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                state,
                query,
                row_slot,
                string_slot,
                required - 1,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(attached.value, 0)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                state,
                query,
                row_slot,
                string_slot,
                required,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(attached.value, 4 * 4)
            state_domain = DictionaryDomain()
            self.assertEqual(
                self.library.tqex_string_dictionary_state_domain_info(
                    state, ctypes.byref(state_domain), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            batch_domain = DictionaryDomain()
            self.assertEqual(
                self.library.tqex_batch_query_dictionary_domain(
                    query,
                    string_slot,
                    ctypes.byref(batch_domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(batch_domain.id, state_domain.id)
            self.assertEqual(batch_domain.cardinality, state_domain.cardinality)
            self.assertEqual(batch_domain.semantics, 2)
        finally:
            if query:
                self.library.tqex_batch_destroy(query)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    def _assert_contiguous_attach_uses_views_and_code_only_attach(self, device):
        _, state, _ = self._create_state(device=device)
        build, build_row_slot, build_string_slot = self._create_batch(
            [2, 0, 3, 1], [b"c", b"a", b"d", b"b"], device=device
        )
        raw_query = None
        code_only_query = None
        arbitrary_query = None
        try:
            self._update(state, build, build_row_slot, build_string_slot)
            self._finalize(state, expected_rows=4)
            required = self._estimate(state, 3, rows=4)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)

            raw_query, row_slot, string_slot = self._create_batch(
                [0, 1, 2, 3], [b"a", b"b", b"c", b"d"], device=device
            )
            attached = ctypes.c_int64(-1)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                state,
                raw_query,
                row_slot,
                string_slot,
                required,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(attached.value, 0)

            code_only_query, row_slot = self._create_rowid_batch(
                [0, 1, 2, 3], device=device
            )
            self.assertEqual(self.library.tqex_batch_column_count(code_only_query), 1)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                state,
                code_only_query,
                row_slot,
                -1,
                required,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(attached.value, 0)
            self.assertEqual(self.library.tqex_batch_column_count(code_only_query), 2)
            domain = DictionaryDomain()
            self.assertEqual(
                self.library.tqex_batch_query_dictionary_domain(
                    code_only_query,
                    1,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(domain.semantics, 2)

            arbitrary_query, row_slot = self._create_rowid_batch(
                [3, 0, 2], device=device
            )
            arbitrary_required = self._estimate(state, 3, rows=3)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                state,
                arbitrary_query,
                row_slot,
                -1,
                arbitrary_required,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertEqual(attached.value, 3 * (4 + 1))
        finally:
            for batch in (raw_query, code_only_query, arbitrary_query, build):
                if batch:
                    self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    def test_contiguous_attach_uses_views_and_code_only_attach_appends_column(self):
        self._assert_contiguous_attach_uses_views_and_code_only_attach(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_contiguous_attach_uses_views_and_code_only_attach(self):
        self._assert_contiguous_attach_uses_views_and_code_only_attach(0)

    def test_missing_or_duplicate_rowid_fails_closed(self):
        _, state, _ = self._create_state()
        batch, row_slot, string_slot = self._create_batch(
            [1, 1], [b"a", b"b"]
        )
        try:
            self._update(state, batch, row_slot, string_slot)
            status, detail = self._finalize(
                state, expected_rows=2, expect_success=False
            )
            self.assertNotEqual(status, 0)
            self.assertIn("unique", detail)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_phase(state), 1
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

        _, negative, _ = self._create_state()
        negative_batch, row_slot, string_slot = self._create_batch(
            [-1], [b"negative"]
        )
        try:
            self._update(negative, negative_batch, row_slot, string_slot)
            status, detail = self._finalize(
                negative, expected_rows=1, expect_success=False
            )
            self.assertNotEqual(status, 0)
            self.assertIn("non-negative", detail)
        finally:
            self.library.tqex_batch_destroy(negative_batch)
            self.library.tqex_string_dictionary_state_destroy(negative)

        reference, batches, _, _, _ = self._build_reference_state()
        missing = None
        try:
            missing, row_slot, string_slot = self._create_batch(
                [999], [b"unknown"]
            )
            attached = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            required = self._estimate(reference, 3, rows=1)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                reference,
                missing,
                row_slot,
                string_slot,
                required,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(attached.value, 0)
            domain = DictionaryDomain()
            self.assertEqual(
                self.library.tqex_batch_query_dictionary_domain(
                    missing,
                    string_slot,
                    ctypes.byref(domain),
                    error,
                    len(error),
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(domain.semantics, 0)
        finally:
            if missing:
                self.library.tqex_batch_destroy(missing)
            for item in batches:
                self.library.tqex_batch_destroy(item)
            self.library.tqex_string_dictionary_state_destroy(reference)

    def test_update_budget_rejection_leaves_build_state_reusable(self):
        _, estimator, _ = self._create_state()
        required = self._estimate(estimator, 1, rows=1, string_bytes=1)
        self.library.tqex_string_dictionary_state_destroy(estimator)
        _, state, _ = self._create_state(
            max_live=required - 1
        )
        batch, row_slot, string_slot = self._create_batch([1], [b"a"])
        try:
            status, detail = self._update(
                state, batch, row_slot, string_slot, expect_success=False
            )
            self.assertNotEqual(status, 0)
            self.assertIn("live payload", detail)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_row_count(state), 0
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_current_live_payload_bytes(state),
                8,
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

        _, exact, _ = self._create_state(
            max_live=required
        )
        exact_batch, exact_row_slot, exact_string_slot = self._create_batch(
            [1], [b"a"]
        )
        try:
            self._update(exact, exact_batch, exact_row_slot, exact_string_slot)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_peak_live_payload_bytes(exact),
                required,
            )
        finally:
            self.library.tqex_batch_destroy(exact_batch)
            self.library.tqex_string_dictionary_state_destroy(exact)

    def test_incomplete_row_coverage_rejects_finalize(self):
        _, state, _ = self._create_state()
        batch, row_slot, string_slot = self._create_batch([1], [b"a"])
        try:
            self._update(state, batch, row_slot, string_slot)
            status, detail = self._finalize(
                state, expected_rows=2, expect_success=False
            )
            self.assertNotEqual(status, 0)
            self.assertIn("expected_row_count", detail)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_phase(state), 1
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    def test_prefix_boundaries_long_duplicates_and_late_difference(self):
        prefix = b"p" * 70
        values = [
            b"x" * 6,
            b"x" * 7,
            b"x" * 8,
            b"x" * 14,
            prefix + b"\x00",
            prefix + b"\x01",
            prefix + b"\x00",
            b"a\x00b",
            b"\xff",
            "雪人".encode("utf-8"),
        ]
        _, state, _ = self._create_state(max_rows=len(values))
        batch, row_slot, string_slot = self._create_batch(
            list(range(len(values))), values
        )
        try:
            self._update(state, batch, row_slot, string_slot)
            self._finalize(state, expected_rows=len(values))
            categories = sorted(set(values))
            self.assertEqual(
                self._export(state, list(range(len(categories)))),
                (categories, [1] * len(categories)),
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    def test_update_after_finalize_and_attach_validity_drift_fail_closed(self):
        state, batches, _, _, _ = self._build_reference_state()
        extra = drift = None
        try:
            extra, row_slot, string_slot = self._create_batch([90], [b"late"])
            status, detail = self._update(
                state, extra, row_slot, string_slot, expect_success=False
            )
            self.assertNotEqual(status, 0)
            self.assertIn("already finalized", detail)

            drift, row_slot, string_slot = self._create_batch(
                [50], [b"now-valid"], [1]
            )
            attached = ctypes.c_int64(-1)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            required = self._estimate(state, 3, rows=1)
            status = self.library.tqex_string_dictionary_state_attach_batch(
                state,
                drift,
                row_slot,
                string_slot,
                required,
                ctypes.byref(attached),
                error,
                len(error),
            )
            self.assertNotEqual(status, 0)
            self.assertIn("validity differs", error.value.decode())
            self.assertEqual(attached.value, 0)
        finally:
            if extra:
                self.library.tqex_batch_destroy(extra)
            if drift:
                self.library.tqex_batch_destroy(drift)
            for item in batches:
                self.library.tqex_batch_destroy(item)
            self.library.tqex_string_dictionary_state_destroy(state)

    def _run_large_byte_exact_budget_case(self, device_index):
        left = b"a" + b"x" * (600 * 1024)
        right = b"b" + b"y" * (600 * 1024)
        total_bytes = len(left) + len(right)
        _, estimator, _ = self._create_state(
            max_rows=2,
            max_unique=2,
            max_bytes=total_bytes,
            max_live=512 * 1024 * 1024,
            device=device_index,
        )
        estimator_batch, row_slot, string_slot = self._create_batch(
            [2, 1], [right, left], device=device_index
        )
        try:
            update_required = self._estimate(
                estimator, 1, rows=2, string_bytes=total_bytes
            )
            self._update(estimator, estimator_batch, row_slot, string_slot)
            finalize_required = self._estimate(
                estimator, 2, rows=2, string_bytes=total_bytes
            )
            required = max(update_required, finalize_required)
        finally:
            self.library.tqex_batch_destroy(estimator_batch)
            self.library.tqex_string_dictionary_state_destroy(estimator)

        _, rejected, _ = self._create_state(
            max_rows=2,
            max_unique=2,
            max_bytes=total_bytes,
            max_live=required - 1,
            device=device_index,
        )
        rejected_batch, row_slot, string_slot = self._create_batch(
            [1, 2], [left, right], device=device_index
        )
        try:
            status, detail = self._update(
                rejected,
                rejected_batch,
                row_slot,
                string_slot,
                expect_success=False,
            )
            if status == 0:
                status, detail = self._finalize(
                    rejected, expected_rows=2, expect_success=False
                )
                self.assertEqual(
                    self.library.tqex_string_dictionary_state_phase(rejected), 1
                )
            else:
                self.assertEqual(
                    self.library.tqex_string_dictionary_state_row_count(rejected), 0
                )
            self.assertNotEqual(status, 0)
            self.assertIn("live payload", detail)
        finally:
            self.library.tqex_batch_destroy(rejected_batch)
            self.library.tqex_string_dictionary_state_destroy(rejected)

        _, exact, _ = self._create_state(
            max_rows=2,
            max_unique=2,
            max_bytes=total_bytes,
            max_live=required,
            device=device_index,
        )
        exact_batch, row_slot, string_slot = self._create_batch(
            [2, 1], [right, left], device=device_index
        )
        try:
            self._update(exact, exact_batch, row_slot, string_slot)
            self._finalize(exact, expected_rows=2)
            output = self._export(exact, [1, 0], max_bytes=total_bytes)
            peak = self.library.tqex_string_dictionary_state_peak_live_payload_bytes(exact)
            resident = self.library.tqex_string_dictionary_state_current_live_payload_bytes(exact)
            self.assertEqual(output, ([right, left], [1, 1]))
            self.assertEqual(peak, required)
            return output, required, resident
        finally:
            self.library.tqex_batch_destroy(exact_batch)
            self.library.tqex_string_dictionary_state_destroy(exact)

    def test_large_byte_cpu_exact_estimator_budget(self):
        output, required, resident = self._run_large_byte_exact_budget_case(-1)
        self.assertEqual(len(output[0]), 2)
        self.assertLess(required, 512 * 1024 * 1024)
        self.assertLess(resident, required)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_large_byte_exact_estimator_budget_matches_cpu(self):
        cpu = self._run_large_byte_exact_budget_case(-1)
        cuda = self._run_large_byte_exact_budget_case(0)
        self.assertEqual(cuda, cpu)

    def test_finalize_estimator_exact_budget_and_budget_minus_one(self):
        _, estimator, _ = self._create_state()
        estimator_batch, row_slot, string_slot = self._create_batch(
            [1], [b"alpha"]
        )
        try:
            self._update(estimator, estimator_batch, row_slot, string_slot)
            required = self._estimate(
                estimator, 2, rows=1, string_bytes=5
            )
        finally:
            self.library.tqex_batch_destroy(estimator_batch)
            self.library.tqex_string_dictionary_state_destroy(estimator)

        _, rejected, _ = self._create_state(max_live=required - 1)
        rejected_batch, row_slot, string_slot = self._create_batch(
            [1], [b"alpha"]
        )
        try:
            self._update(rejected, rejected_batch, row_slot, string_slot)
            status, detail = self._finalize(
                rejected, expected_rows=1, expect_success=False
            )
            self.assertNotEqual(status, 0)
            self.assertIn("live payload", detail)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_phase(rejected), 1
            )
        finally:
            self.library.tqex_batch_destroy(rejected_batch)
            self.library.tqex_string_dictionary_state_destroy(rejected)

        _, exact, _ = self._create_state(max_live=required)
        exact_batch, row_slot, string_slot = self._create_batch([1], [b"alpha"])
        try:
            self._update(exact, exact_batch, row_slot, string_slot)
            self._finalize(exact, expected_rows=1)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_peak_live_payload_bytes(exact),
                required,
            )
        finally:
            self.library.tqex_batch_destroy(exact_batch)
            self.library.tqex_string_dictionary_state_destroy(exact)

    def test_clickbench_1m_measured_dictionary_dimensions_fit_512mib(self):
        tile = 1 << 20
        radix_tile = 512 << 10

        def required(input_bytes, categories, category_bytes):
            rows = valid_rows = 1_000_000
            persistent = 17 * rows + 8 + input_bytes
            stage_a = persistent + 16 * (rows + 1) + 16 * (valid_rows + 1)
            exact_tile = max(
                64 * min(7 * valid_rows, radix_tile),
                64 * min(64 * valid_rows, tile),
            )
            exact = 192 * (valid_rows + 1) + exact_tile
            stage_b = stage_a + exact
            final_payload = (
                13 * rows + 8 * (categories + 1) + category_bytes
            )
            stage_c = (
                stage_a
                + 16 * (valid_rows + 1)
                + final_payload
                + 32 * (rows + 1)
                + 48 * (categories + 1)
                + 64 * min(category_bytes, tile)
            )
            return max(stage_a, stage_b, stage_c)

        measured = {
            "SearchPhrase": required(3_530_000, 18_316, 1_040_000),
            "URL": required(88_560_000, 275_494, 35_330_000),
            "Title": required(138_410_000, 73_970, 12_630_000),
        }
        self.assertEqual(
            measured,
            {
                "SearchPhrase": 311_639_096,
                "URL": 396_669_096,
                "Title": 446_519_096,
            },
        )
        self.assertTrue(
            all(value < 512 * 1024 * 1024 for value in measured.values())
        )

    def test_16384_long_repeated_class_exact_compare_budget(self):
        row_count = 16_384
        value = b"r" * 64 + b"\x00"
        total_bytes = row_count * len(value)
        values = [value] * row_count
        row_ids = list(range(row_count))

        _, estimator, _ = self._create_state(
            max_rows=row_count,
            max_unique=1,
            max_bytes=total_bytes,
            max_live=512 * 1024 * 1024,
        )
        estimator_batch, row_slot, string_slot = self._create_batch(
            row_ids, values
        )
        try:
            update_required = self._estimate(
                estimator, 1, rows=row_count, string_bytes=total_bytes
            )
            self._update(
                estimator, estimator_batch, row_slot, string_slot
            )
            finalize_required = self._estimate(
                estimator, 2, rows=1, string_bytes=len(value)
            )
            required = max(update_required, finalize_required)
        finally:
            self.library.tqex_batch_destroy(estimator_batch)
            self.library.tqex_string_dictionary_state_destroy(estimator)

        _, rejected, _ = self._create_state(
            max_rows=row_count,
            max_unique=1,
            max_bytes=total_bytes,
            max_live=required - 1,
        )
        rejected_batch, row_slot, string_slot = self._create_batch(
            row_ids, values
        )
        try:
            status, detail = self._update(
                rejected,
                rejected_batch,
                row_slot,
                string_slot,
                expect_success=False,
            )
            if status == 0:
                status, detail = self._finalize(
                    rejected,
                    expected_rows=row_count,
                    expect_success=False,
                )
            self.assertNotEqual(status, 0)
            self.assertIn("live payload", detail)
            self.assertNotEqual(
                self.library.tqex_string_dictionary_state_phase(rejected), 2
            )
        finally:
            self.library.tqex_batch_destroy(rejected_batch)
            self.library.tqex_string_dictionary_state_destroy(rejected)

        _, exact, _ = self._create_state(
            max_rows=row_count,
            max_unique=1,
            max_bytes=total_bytes,
            max_live=required,
        )
        exact_batch, row_slot, string_slot = self._create_batch(
            row_ids, values
        )
        try:
            self._update(exact, exact_batch, row_slot, string_slot)
            self._finalize(exact, expected_rows=row_count)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_category_count(exact),
                1,
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_peak_live_payload_bytes(exact),
                required,
            )
        finally:
            self.library.tqex_batch_destroy(exact_batch)
            self.library.tqex_string_dictionary_state_destroy(exact)

    def test_injected_post_publish_failure_poison_metrics(self):
        _, state, _ = self._create_state()
        batch, row_slot, string_slot = self._create_batch([1], [b"a"])
        try:
            self._update(state, batch, row_slot, string_slot)
            previous = os.environ.get(
                "TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH"
            )
            os.environ["TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH"] = "1"
            try:
                status, detail = self._finalize(state, expect_success=False)
            finally:
                if previous is None:
                    os.environ.pop(
                        "TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH", None
                    )
                else:
                    os.environ[
                        "TQEX_TEST_STRING_DICTIONARY_FAIL_AFTER_PUBLISH"
                    ] = previous
            self.assertNotEqual(status, 0)
            self.assertIn("injected", detail)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_phase(state), 3
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_row_count(state), -1
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_exact_dictionary_matches_cpu(self):
        cpu_state, cpu_batches, _, values, validity = self._build_reference_state(-1)
        cuda_state, cuda_batches, _, _, _ = self._build_reference_state(0)
        try:
            categories = sorted(set(value for value, valid in zip(values, validity) if valid))
            codes = list(range(len(categories) - 1, -1, -1))
            cpu = self._export(cpu_state, codes)
            cuda = self._export(cuda_state, codes)
            self.assertEqual(cuda, cpu)
        finally:
            for batch in cpu_batches + cuda_batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(cpu_state)
            self.library.tqex_string_dictionary_state_destroy(cuda_state)

    def test_sources_keep_build_device_resident_and_bounded(self):
        source = SOURCE.read_text(encoding="utf-8")
        tcr = TCR_SOURCE.read_text(encoding="utf-8")
        update_region = source.split(
            'extern "C" int32_t tqex_string_dictionary_state_update_batch', 1
        )[1].split(
            'extern "C" int32_t tqex_string_dictionary_state_finalize', 1
        )[0]
        finalize_region = source.split(
            'extern "C" int32_t tqex_string_dictionary_state_finalize', 1
        )[1].split(
            'extern "C" int32_t tqex_string_dictionary_state_attach_batch', 1
        )[0]
        self.assertNotIn("to(at::kCPU)", update_region)
        self.assertNotIn("to(at::kCPU)", finalize_region)
        self.assertNotIn("unordered_map", source)
        self.assertIn("EstimateLivePayload", update_region)
        self.assertIn("EstimateLivePayload", finalize_region)
        self.assertIn(
            "tqex_string_dictionary_state_estimate_live_payload", source
        )
        self.assertIn("kRadixMatrixElementCap", tcr)
        self.assertIn("kGatherOutputByteChunk = 1LL << 20", tcr)
        self.assertIn("GatherStringsWorkspaceBytes", source)
        self.assertIn("ExactLexWorkspaceBytes", source)
        self.assertIn("kExactCompareByteChunk = 64", tcr)
        self.assertNotIn("++byte", tcr)
        self.assertIn("byte_base += kGatherOutputByteChunk", tcr)
        self.assertNotIn("for (int64_t row =", tcr)


if __name__ == "__main__":
    unittest.main()
