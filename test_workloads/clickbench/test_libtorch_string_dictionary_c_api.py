import ctypes
import concurrent.futures
import os
import statistics
import subprocess
import sys
import textwrap
import time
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


class StringState(ctypes.Structure):
    pass


class SelectedExport(ctypes.Structure):
    pass


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class StringLiteral(ctypes.Structure):
    _fields_ = [
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("byte_length", ctypes.c_int64),
    ]


class StringPredicate(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("like_kind", ctypes.c_int32),
        ("dictionary_code_valid", ctypes.c_int32),
        ("negate", ctypes.c_int32),
        ("dictionary_code", ctypes.c_int32),
        ("reserved2", ctypes.c_int32),
        ("literal", StringLiteral),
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
        cls.library.tqex_string_dictionary_state_set_host_category_mirror_budget.argtypes = [
            ctypes.POINTER(DictionaryState), ctypes.c_int64,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        cls.library.tqex_string_dictionary_state_set_host_category_mirror_budget.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_host_category_mirror_ready.argtypes = [
            ctypes.POINTER(DictionaryState)
        ]
        cls.library.tqex_string_dictionary_state_host_category_mirror_ready.restype = ctypes.c_int32
        cls.library.tqex_string_dictionary_state_host_category_mirror_owned_bytes.argtypes = [
            ctypes.POINTER(DictionaryState)
        ]
        cls.library.tqex_string_dictionary_state_host_category_mirror_owned_bytes.restype = ctypes.c_int64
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
        cls.library.tqex_string_state_create.argtypes = [
            ctypes.POINTER(StringPredicate),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.POINTER(StringState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_create.restype = ctypes.c_int32
        cls.library.tqex_string_state_evaluate_batch.argtypes = [
            ctypes.POINTER(StringState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_evaluate_batch.restype = ctypes.c_int32
        cls.library.tqex_string_state_evaluate_dictionary_batch.argtypes = [
            ctypes.POINTER(StringState),
            ctypes.POINTER(DictionaryState),
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_string_state_evaluate_dictionary_batch.restype = ctypes.c_int32
        cls.library.tqex_string_state_destroy.argtypes = [
            ctypes.POINTER(StringState)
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

        for name in (
            "predicate_lut_entry_count",
            "predicate_lut_payload_bytes",
            "predicate_lut_build_count",
            "predicate_lut_hit_count",
            "predicate_lut_rejection_count",
        ):
            function = getattr(
                cls.library, f"tqex_string_dictionary_state_{name}"
            )
            function.argtypes = [ctypes.POINTER(DictionaryState)]
            function.restype = ctypes.c_int64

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
        cls.library.tqex_batch_compact.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.POINTER(BatchState)),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_compact.restype = ctypes.c_int32
        cls.library.tqex_batch_row_count.argtypes = [
            ctypes.POINTER(BatchState)
        ]
        cls.library.tqex_batch_row_count.restype = ctypes.c_int64
        cls.library.tqex_batch_export_selection.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_export_selection.restype = ctypes.c_int32
        cls.library.tqex_batch_reset_selection.argtypes = [
            ctypes.POINTER(BatchState),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        cls.library.tqex_batch_reset_selection.restype = ctypes.c_int32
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

    def _attach(self, state, batch, row_slot, string_slot):
        attached = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        required = self._estimate(
            state,
            3,
            rows=self.library.tqex_string_dictionary_state_row_count(state),
        )
        status = self.library.tqex_string_dictionary_state_attach_batch(
            state,
            batch,
            row_slot,
            string_slot,
            required,
            ctypes.byref(attached),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return attached.value

    def _make_string_state(
        self,
        kind,
        like_kind,
        literal,
        *,
        negate=0,
        dictionary_code_valid=0,
        dictionary_code=0,
        device=-1,
    ):
        literal_buffer = _u8(literal) if literal else None
        predicate = StringPredicate(
            kind=kind,
            like_kind=like_kind,
            dictionary_code_valid=dictionary_code_valid,
            negate=negate,
            dictionary_code=dictionary_code,
            reserved2=0,
            literal=StringLiteral(
                ctypes.cast(literal_buffer, ctypes.POINTER(ctypes.c_uint8))
                if literal_buffer is not None
                else None,
                len(literal),
            ),
        )
        state = ctypes.POINTER(StringState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_state_create(
            ctypes.byref(predicate),
            device,
            ctypes.byref(state),
            error,
            len(error),
        )
        self.assertEqual(status, 0, error.value.decode())
        return state, literal_buffer

    def _evaluate_dictionary_predicate(
        self, string_state, dictionary, batch, string_slot, max_cache_bytes
    ):
        used_lut = ctypes.c_int32(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_state_evaluate_dictionary_batch(
            string_state,
            dictionary,
            batch,
            string_slot,
            max_cache_bytes,
            ctypes.byref(used_lut),
            error,
            len(error),
        )
        return status, used_lut.value, error.value.decode()

    def _selection(self, batch):
        row_count = self.library.tqex_batch_row_count(batch)
        rows = (ctypes.c_int64 * max(1, row_count))()
        count = ctypes.c_int64(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_export_selection(
            batch, rows, len(rows), ctypes.byref(count), error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())
        return list(rows[: count.value])

    def _reset_selection(self, batch):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_batch_reset_selection(
            batch, error, len(error)
        )
        self.assertEqual(status, 0, error.value.decode())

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

    def _set_host_mirror_budget(self, state, budget, expect_success=True):
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        status = self.library.tqex_string_dictionary_state_set_host_category_mirror_budget(
            state, budget, error, len(error))
        if expect_success:
            self.assertEqual(status, 0, error.value.decode())
        else:
            self.assertNotEqual(status, 0)
        return error.value.decode()

    def _assert_host_category_mirror(self, device):
        for values, validity in (
            ([b"", b"a\x00b", "雪é".encode(), b"\xff", b"a\x00b", b"ignored"],
             [1, 1, 1, 1, 1, 0]),
            ([b"ignored", b"also-ignored"], [0, 0]),
        ):
            categories = sorted({v for v, valid in zip(values, validity) if valid})
            mirror_bytes = (len(categories) + 1) * 8 + sum(map(len, categories))
            original_payload = len(values) * 13 + mirror_bytes
            for budget in (0, mirror_bytes - 1, mirror_bytes):
                with self.subTest(device=device, categories=categories, budget=budget):
                    _, state, _ = self._create_state(device=device)
                    batch, row_slot, string_slot = self._create_batch(
                        list(range(len(values))), values, validity, device=device)
                    try:
                        self.assertEqual(self.library.tqex_string_dictionary_state_host_category_mirror_ready(state), 0)
                        self._set_host_mirror_budget(state, budget)
                        self._update(state, batch, row_slot, string_slot)
                        self._finalize(state)
                        expected_ready = int(device == -1 or budget >= mirror_bytes)
                        expected_owned = mirror_bytes if device >= 0 and expected_ready else 0
                        self.assertEqual(self.library.tqex_string_dictionary_state_host_category_mirror_ready(state), expected_ready)
                        self.assertEqual(self.library.tqex_string_dictionary_state_host_category_mirror_owned_bytes(state), expected_owned)
                        self.assertEqual(self.library.tqex_string_dictionary_state_current_live_payload_bytes(state), original_payload + expected_owned)
                        self._set_host_mirror_budget(state, 1 << 20, expect_success=False)
                        domain = DictionaryDomain()
                        error = ctypes.create_string_buffer(ERROR_CAPACITY)
                        self.assertEqual(self.library.tqex_string_dictionary_state_domain_info(
                            state, ctypes.byref(domain), error, len(error)), 0)
                        self.assertGreater(domain.id, 0)
                        self.assertEqual((domain.cardinality, domain.semantics), (len(categories), 2))
                        codes = list(reversed(range(len(categories)))) * 2 + [-2147483648, 2147483647]
                        selected_validity = [2] * (len(codes) - 2) + [0, 0]
                        expected = list(reversed(categories)) * 2 + [b"", b""]
                        exact_bytes = sum(map(len, expected))
                        for _ in range(3):
                            self.assertEqual(self._export(state, codes, selected_validity, exact_bytes),
                                             (expected, [1] * (len(codes) - 2) + [0, 0]))
                        self.assertEqual(self.library.tqex_string_dictionary_state_current_live_payload_bytes(state), original_payload + expected_owned)
                        if exact_bytes:
                            result = ctypes.POINTER(SelectedExport)()
                            status = self.library.tqex_string_dictionary_state_export_selected(
                                state, _i32(codes), _u8(selected_validity), len(codes), exact_bytes - 1,
                                ctypes.byref(result), error, len(error))
                            self.assertNotEqual(status, 0)
                            self.assertFalse(result)
                            self.assertIn(b"budget", error.value)
                        result = ctypes.POINTER(SelectedExport)()
                        status = self.library.tqex_string_dictionary_state_export_selected(
                            state, _i32([len(categories)]), _u8([1]), 1, 100,
                            ctypes.byref(result), error, len(error))
                        self.assertNotEqual(status, 0)
                        self.assertFalse(result)
                        self.assertIn(b"out of range", error.value)
                    finally:
                        self.library.tqex_batch_destroy(batch)
                        self.library.tqex_string_dictionary_state_destroy(state)

    def test_host_category_mirror_cpu_alias_has_no_extra_payload(self):
        self._assert_host_category_mirror(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_host_category_mirror_cuda_budget_and_byte_exact_export(self):
        self._assert_host_category_mirror(0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_host_category_mirror_respects_finalize_overlap_budget(self):
        values = [f"category-{i:03d}".encode() for i in range(64)]
        _, state, _ = self._create_state(device=0)
        batch, row_slot, string_slot = self._create_batch(list(range(64)), values, device=0)
        try:
            self._update(state, batch, row_slot, string_slot)
            finalize_peak = self._estimate(state, 2, rows=64, string_bytes=sum(map(len, values)))
            self.assertLessEqual(self.library.tqex_string_dictionary_state_peak_live_payload_bytes(state), finalize_peak)
        finally:
            self.library.tqex_string_dictionary_state_destroy(state)
        _, state, _ = self._create_state(device=0, max_live=finalize_peak)
        try:
            self._set_host_mirror_budget(state, 1 << 20)
            self._update(state, batch, row_slot, string_slot)
            self._finalize(state)
            self.assertEqual(self.library.tqex_string_dictionary_state_host_category_mirror_ready(state), 0)
            self.assertEqual(self.library.tqex_string_dictionary_state_host_category_mirror_owned_bytes(state), 0)
            self.assertLessEqual(self.library.tqex_string_dictionary_state_peak_live_payload_bytes(state), finalize_peak)
            self.assertEqual(self._export(state, [0], max_bytes=len(values[0])), ([values[0]], [1]))
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    def test_host_category_mirror_invalid_budget_and_owned_export_lifetime(self):
        _, state, _ = self._create_state()
        batch, row_slot, string_slot = self._create_batch([0, 1], [b"a\x00b", b"\xff"])
        result = ctypes.POINTER(SelectedExport)()
        try:
            self.assertIn("non-negative", self._set_host_mirror_budget(state, -1, expect_success=False))
            self._update(state, batch, row_slot, string_slot)
            self._finalize(state)
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            status = self.library.tqex_string_dictionary_state_export_selected(
                state, _i32([1, 0, -99]), _u8([1, 1, 0]), 3, 4,
                ctypes.byref(result), error, len(error))
            self.assertEqual(status, 0, error.value.decode())
            self.library.tqex_string_dictionary_state_destroy(state)
            state = None
            view = SelectedView()
            self.assertEqual(self.library.tqex_string_dictionary_selected_export_view(
                result, ctypes.byref(view), error, len(error)), 0)
            self.assertEqual(bytes(view.bytes[:view.byte_count]), b"\xffa\x00b")
            self.assertEqual(list(view.offsets[:4]), [0, 1, 4, 4])
            self.assertEqual(list(view.validity[:3]), [1, 1, 0])
        finally:
            if result:
                self.library.tqex_string_dictionary_selected_export_destroy(result)
            if state:
                self.library.tqex_string_dictionary_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
        self.assertEqual(self.library.tqex_string_dictionary_state_host_category_mirror_ready(None), -1)
        self.assertEqual(self.library.tqex_string_dictionary_state_host_category_mirror_owned_bytes(None), -1)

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

    def test_selected_host_indices_preserve_validity_and_reject_bad_valid_codes(self):
        for device in (-1, 0):
            if device == 0 and not torch.cuda.is_available():
                continue
            with self.subTest(device=device):
                state, batches, _, values, validity = self._build_reference_state(device)
                try:
                    categories = sorted(set(value for value, valid in zip(values, validity) if valid))
                    self.assertEqual(self._export(state, [-99, len(categories), 1], [0, 0, 2]),
                                     ([b'', b'', categories[1]], [0, 0, 1]))
                    self.assertEqual(self._export(state, []), ([], []))
                    result = ctypes.POINTER(SelectedExport)()
                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_string_dictionary_state_export_selected(
                        state, _i32([len(categories)]), _u8([2]), 1, 100,
                        ctypes.byref(result), error, len(error))
                    self.assertNotEqual(status, 0)
                    self.assertFalse(result)
                    self.assertIn(b'out of range', error.value)
                finally:
                    for batch in batches:
                        self.library.tqex_batch_destroy(batch)
                    self.library.tqex_string_dictionary_state_destroy(state)

    def test_empty_dictionary_exports_nulls_and_selected_byte_cap_is_enforced(self):
        for device in (-1, 0):
            if device == 0 and not torch.cuda.is_available():
                continue
            with self.subTest(device=device):
                _, state, _ = self._create_state(device=device)
                batch, row_slot, string_slot = self._create_batch(
                    [0, 1], [b'', b''], [0, 0], device=device)
                try:
                    self._update(state, batch, row_slot, string_slot)
                    self._finalize(state)
                    self.assertEqual(self._export(state, [0, -1], [0, 0], max_bytes=0),
                                     ([b'', b''], [0, 0]))
                finally:
                    self.library.tqex_batch_destroy(batch)
                    self.library.tqex_string_dictionary_state_destroy(state)
                state, batches, _, _, _ = self._build_reference_state(device)
                try:
                    result = ctypes.POINTER(SelectedExport)()
                    error = ctypes.create_string_buffer(ERROR_CAPACITY)
                    status = self.library.tqex_string_dictionary_state_export_selected(
                        state, _i32([1]), None, 1, 0, ctypes.byref(result), error, len(error))
                    self.assertNotEqual(status, 0)
                    self.assertFalse(result)
                    self.assertIn(b'budget', error.value)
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

    def test_compact_preserves_code_only_dictionary_sidecar(self):
        # The dense filtered replay input compacts a resident morsel down to the
        # rows its predicates select. A dictionary code-only VARCHAR sidecar has
        # no row payload (its offsets/bytes alias the immutable dictionary and
        # its empty offset view is deliberately non-contiguous), so the gather
        # must project validity/codes and keep the authoritative domain instead
        # of routing the sidecar through the raw VARCHAR page validation.
        state, batches, _, _, _ = self._build_reference_state()
        query = None
        compacted = ctypes.POINTER(BatchState)()
        try:
            query, row_slot = self._create_rowid_batch([60, 10, 30, 50])
            attached = self._attach(state, query, row_slot, -1)
            # Codes plus validity, not a row-shaped payload.
            self.assertGreater(attached, 0)
            state_domain = DictionaryDomain()
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_domain_info(
                    state, ctypes.byref(state_domain), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            code_slot = self.library.tqex_batch_column_count(query) - 1
            before = DictionaryDomain()
            self.assertEqual(
                self.library.tqex_batch_query_dictionary_domain(
                    query, code_slot, ctypes.byref(before), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(before.id, state_domain.id)

            rows = _i64([3, 1])
            status = self.library.tqex_batch_compact(
                query, 2, rows, 2, ctypes.byref(compacted), error, len(error)
            )
            self.assertEqual(status, 0, error.value.decode())
            self.assertTrue(compacted)
            self.assertEqual(self.library.tqex_batch_row_count(compacted), 2)
            self.assertEqual(
                self.library.tqex_batch_column_count(compacted),
                self.library.tqex_batch_column_count(query),
            )
            after = DictionaryDomain()
            self.assertEqual(
                self.library.tqex_batch_query_dictionary_domain(
                    compacted, code_slot, ctypes.byref(after), error, len(error)
                ),
                0,
                error.value.decode(),
            )
            self.assertEqual(
                (after.id, after.cardinality, after.semantics),
                (before.id, before.cardinality, before.semantics),
            )
        finally:
            for batch in (query, compacted):
                if batch:
                    self.library.tqex_batch_destroy(batch)
            for batch in batches:
                self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(state)

    def _assert_code_only_predicate_null_replay(self, device):
        for validity in ([1, 1, 0, 1], [0, 0, 0, 0]):
            with self.subTest(validity=validity):
                values = [b"", b"alpha", b"ignored-null", b"beta"]
                _, dictionary, _ = self._create_state(device=device)
                build, row_slot, string_slot = self._create_batch(
                    list(range(4)), values, validity, device=device
                )
                query = predicate = None
                try:
                    self._update(dictionary, build, row_slot, string_slot)
                    self._finalize(dictionary, expected_rows=4)
                    query, row_slot = self._create_rowid_batch(
                        [3, 2, 0, 1], device=device
                    )
                    self._attach(dictionary, query, row_slot, -1)
                    self.library.tqex_batch_destroy(build)
                    build = None
                    predicate, literal_owner = self._make_string_state(
                        2, 0, b"", device=device
                    )
                    for _ in range(3):
                        self._reset_selection(query)
                        status, used, detail = self._evaluate_dictionary_predicate(
                            predicate, dictionary, query, 1, 1 << 20
                        )
                        self.assertEqual(status, 0, detail)
                        self.assertEqual(used, 1)
                        self.assertEqual(
                            self._selection(query), [0, 3] if any(validity) else []
                        )
                    _ = literal_owner
                finally:
                    if predicate:
                        self.library.tqex_string_state_destroy(predicate)
                    if query:
                        self.library.tqex_batch_destroy(query)
                    if build:
                        self.library.tqex_batch_destroy(build)
                    self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_code_only_predicate_null_replay_cpu(self):
        self._assert_code_only_predicate_null_replay(-1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_code_only_predicate_null_replay_cuda(self):
        self._assert_code_only_predicate_null_replay(0)

    def test_predicate_lut_evaluates_each_category_once_for_all_shapes_cpu(self):
        values = [
            b"",
            b"alpha",
            b"alphabet",
            b"betalpha",
            b"omega-alpha",
            b"alpha-mid-omega",
            b"alpha\x00omega",
            "雪-alpha-omega-人".encode("utf-8"),
            b"alpha",
            b"ignored-null",
        ]
        validity = [1] * 9 + [0]
        row_ids = list(range(len(values)))
        _, dictionary, _ = self._create_state(
            max_rows=len(values), max_unique=len(values), max_live=1 << 30
        )
        build, row_slot, string_slot = self._create_batch(
            row_ids, values, validity
        )
        try:
            self._update(dictionary, build, row_slot, string_slot)
            self._finalize(dictionary, expected_rows=len(values))
            self._attach(dictionary, build, row_slot, string_slot)
            cases = [
                (1, 0, b"alpha", 0, [1, 8]),
                (2, 0, b"alpha", 0, [0, 2, 3, 4, 5, 6, 7]),
                (3, 1, b"alpha", 0, [1, 8]),
                (3, 2, b"alpha", 0, [1, 2, 5, 6, 8]),
                (3, 3, b"alpha", 0, [1, 3, 4, 8]),
                (3, 4, b"pha", 0, [1, 2, 3, 4, 5, 6, 7, 8]),
                (3, 5, b"%alpha%omega%", 0, [5, 6, 7]),
                (3, 4, b"pha", 1, [0]),
            ]
            for expected_builds, (kind, like_kind, literal, negate, expected) in enumerate(
                cases, start=1
            ):
                with self.subTest(
                    kind=kind, like_kind=like_kind, literal=literal, negate=negate
                ):
                    state, literal_buffer = self._make_string_state(
                        kind, like_kind, literal, negate=negate
                    )
                    try:
                        self._reset_selection(build)
                        status, used_lut, detail = self._evaluate_dictionary_predicate(
                            state,
                            dictionary,
                            build,
                            string_slot,
                            1 << 20,
                        )
                        self.assertEqual(status, 0, detail)
                        self.assertEqual(used_lut, 1)
                        self.assertEqual(self._selection(build), expected)
                    finally:
                        self.library.tqex_string_state_destroy(state)
                        _ = literal_buffer

                    # A separately compiled predicate state with the same key
                    # must reuse the dictionary-owned LUT.
                    hit_state, hit_buffer = self._make_string_state(
                        kind, like_kind, literal, negate=negate
                    )
                    try:
                        self._reset_selection(build)
                        status, used_lut, detail = self._evaluate_dictionary_predicate(
                            hit_state,
                            dictionary,
                            build,
                            string_slot,
                            1 << 20,
                        )
                        self.assertEqual(status, 0, detail)
                        self.assertEqual(used_lut, 1)
                        self.assertEqual(self._selection(build), expected)
                    finally:
                        self.library.tqex_string_state_destroy(hit_state)
                        _ = hit_buffer

                    self.assertEqual(
                        self.library.tqex_string_dictionary_state_predicate_lut_build_count(
                            dictionary
                        ),
                        expected_builds,
                    )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_entry_count(
                    dictionary
                ),
                len(cases),
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_hit_count(
                    dictionary
                ),
                len(cases),
            )
            self.assertGreater(
                self.library.tqex_string_dictionary_state_predicate_lut_payload_bytes(
                    dictionary
                ),
                0,
            )
        finally:
            self.library.tqex_batch_destroy(build)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_predicate_lut_budget_rejection_raw_fallback_and_code_only_failure_cpu(self):
        values = [b"alpha", b"beta", b"alphabet", b"ignored-null"]
        validity = [1, 1, 1, 0]
        row_ids = list(range(len(values)))
        _, dictionary, _ = self._create_state(
            max_rows=len(values), max_unique=len(values), max_live=1 << 30
        )
        build, row_slot, string_slot = self._create_batch(
            row_ids, values, validity
        )
        raw_query = code_only = None
        state = wrong_code_state = None
        try:
            self._update(dictionary, build, row_slot, string_slot)
            self._finalize(dictionary, expected_rows=len(values))
            before = self.library.tqex_string_dictionary_state_current_live_payload_bytes(
                dictionary
            )
            state, literal_buffer = self._make_string_state(3, 2, b"alpha")

            raw_query, raw_row_slot, raw_slot = self._create_batch(
                row_ids, values, validity
            )
            status, used_lut, detail = self._evaluate_dictionary_predicate(
                state, dictionary, raw_query, raw_slot, 0
            )
            self.assertEqual(status, 0, detail)
            self.assertEqual(used_lut, 0)
            self.assertEqual(self._selection(raw_query), [0, 2])
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_entry_count(
                    dictionary
                ),
                0,
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_current_live_payload_bytes(
                    dictionary
                ),
                before,
            )

            # Even an attached legacy exact-code hint must be ignored when
            # admission falls back: its integer is not domain-bound in the
            # predicate ABI and therefore cannot replace raw exact bytes.
            self._attach(
                dictionary, raw_query, raw_row_slot, raw_slot
            )
            self._reset_selection(raw_query)
            wrong_code_state, wrong_code_buffer = self._make_string_state(
                1,
                0,
                b"alpha",
                dictionary_code_valid=1,
                dictionary_code=1,
            )
            status, used_lut, detail = self._evaluate_dictionary_predicate(
                wrong_code_state, dictionary, raw_query, raw_slot, 0
            )
            self.assertEqual(status, 0, detail)
            self.assertEqual(used_lut, 0)
            self.assertEqual(self._selection(raw_query), [0])
            _ = wrong_code_buffer

            code_only, code_row_slot = self._create_rowid_batch(row_ids)
            self._attach(dictionary, code_only, code_row_slot, -1)
            status, used_lut, detail = self._evaluate_dictionary_predicate(
                state, dictionary, code_only, 1, 0
            )
            self.assertNotEqual(status, 0)
            self.assertEqual(used_lut, 0)
            self.assertIn("raw VARCHAR payload is unavailable", detail)
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_entry_count(
                    dictionary
                ),
                0,
            )
            _ = literal_buffer
        finally:
            if wrong_code_state:
                self.library.tqex_string_state_destroy(wrong_code_state)
            if state:
                self.library.tqex_string_state_destroy(state)
            for batch in (raw_query, code_only, build):
                if batch:
                    self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_predicate_lut_cache_has_fixed_entry_bound_and_atomic_rejection_cpu(self):
        values = [b"value-0", b"value-1", b"value-2", b"value-3"]
        row_ids = list(range(len(values)))
        _, dictionary, _ = self._create_state(
            max_rows=len(values), max_unique=len(values), max_live=1 << 30
        )
        batch, row_slot, string_slot = self._create_batch(row_ids, values)
        try:
            self._update(dictionary, batch, row_slot, string_slot)
            self._finalize(dictionary, expected_rows=len(values))
            self._attach(dictionary, batch, row_slot, string_slot)
            for index in range(65):
                state, literal_buffer = self._make_string_state(
                    1, 0, f"value-{index}".encode()
                )
                try:
                    self._reset_selection(batch)
                    before_entries = self.library.tqex_string_dictionary_state_predicate_lut_entry_count(
                        dictionary
                    )
                    before_bytes = self.library.tqex_string_dictionary_state_predicate_lut_payload_bytes(
                        dictionary
                    )
                    status, used_lut, detail = self._evaluate_dictionary_predicate(
                        state,
                        dictionary,
                        batch,
                        string_slot,
                        1 << 20,
                    )
                    self.assertEqual(status, 0, detail)
                    self.assertEqual(used_lut, 1 if index < 64 else 0)
                    if index == 64:
                        self.assertEqual(
                            self.library.tqex_string_dictionary_state_predicate_lut_entry_count(
                                dictionary
                            ),
                            before_entries,
                        )
                        self.assertEqual(
                            self.library.tqex_string_dictionary_state_predicate_lut_payload_bytes(
                                dictionary
                            ),
                            before_bytes,
                        )
                finally:
                    self.library.tqex_string_state_destroy(state)
                    _ = literal_buffer
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_entry_count(
                    dictionary
                ),
                64,
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_build_count(
                    dictionary
                ),
                64,
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_rejection_count(
                    dictionary
                ),
                1,
            )
        finally:
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    def test_predicate_lut_single_publication_under_concurrency_cpu(self):
        values = [b"alpha", b"beta", b"alphabet", b"omega"]
        row_ids = list(range(len(values)))
        _, dictionary, _ = self._create_state(
            max_rows=len(values), max_unique=len(values), max_live=1 << 30
        )
        build, row_slot, string_slot = self._create_batch(row_ids, values)
        state = None
        queries = []
        try:
            self._update(dictionary, build, row_slot, string_slot)
            self._finalize(dictionary, expected_rows=len(values))
            state, literal_buffer = self._make_string_state(3, 2, b"alpha")
            for _ in range(8):
                query, query_row_slot, query_string_slot = self._create_batch(
                    row_ids, values
                )
                self._attach(
                    dictionary, query, query_row_slot, query_string_slot
                )
                queries.append((query, query_string_slot))

            def evaluate(item):
                query, query_string_slot = item
                status, used_lut, detail = self._evaluate_dictionary_predicate(
                    state,
                    dictionary,
                    query,
                    query_string_slot,
                    1 << 20,
                )
                return status, used_lut, detail, self._selection(query)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(evaluate, queries))
            for status, used_lut, detail, selected in results:
                self.assertEqual(status, 0, detail)
                self.assertEqual(used_lut, 1)
                self.assertEqual(selected, [0, 2])
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_build_count(
                    dictionary
                ),
                1,
            )
            self.assertEqual(
                self.library.tqex_string_dictionary_state_predicate_lut_hit_count(
                    dictionary
                ),
                7,
            )
            _ = literal_buffer
        finally:
            if state:
                self.library.tqex_string_state_destroy(state)
            for query, _ in queries:
                self.library.tqex_batch_destroy(query)
            self.library.tqex_batch_destroy(build)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_predicate_lut_cuda_parity_all_shapes(self):
        values = [
            b"",
            b"alpha",
            b"alphabet",
            b"betalpha",
            b"omega-alpha",
            b"alpha-mid-omega",
            b"alpha\x00omega",
            "雪-alpha-omega-人".encode("utf-8"),
            b"ignored-null",
        ]
        validity = [1] * 8 + [0]
        row_ids = list(range(len(values)))
        cases = [
            (1, 0, b"alpha"),
            (3, 2, b"alpha"),
            (3, 3, b"alpha"),
            (3, 4, b"pha"),
            (3, 5, b"%alpha%omega%"),
        ]

        def run(device):
            _, dictionary, _ = self._create_state(
                max_rows=len(values),
                max_unique=len(values),
                max_live=1 << 30,
                device=device,
            )
            batch, row_slot, string_slot = self._create_batch(
                row_ids, values, validity, device=device
            )
            try:
                self._update(dictionary, batch, row_slot, string_slot)
                self._finalize(dictionary, expected_rows=len(values))
                self._attach(dictionary, batch, row_slot, string_slot)
                selections = []
                for kind, like_kind, literal in cases:
                    state, literal_buffer = self._make_string_state(
                        kind, like_kind, literal, device=device
                    )
                    try:
                        self._reset_selection(batch)
                        status, used_lut, detail = self._evaluate_dictionary_predicate(
                            state,
                            dictionary,
                            batch,
                            string_slot,
                            1 << 20,
                        )
                        self.assertEqual(status, 0, detail)
                        self.assertEqual(used_lut, 1)
                        selections.append(self._selection(batch))
                    finally:
                        self.library.tqex_string_state_destroy(state)
                        _ = literal_buffer
                return selections
            finally:
                self.library.tqex_batch_destroy(batch)
                self.library.tqex_string_dictionary_state_destroy(dictionary)

        self.assertEqual(run(0), run(-1))

    @unittest.skipUnless(
        os.environ.get("TQEX_RUN_STRING_LUT_AB") == "1",
        "set TQEX_RUN_STRING_LUT_AB=1 for the focused A/B",
    )
    def test_predicate_lut_warm_ab(self):
        device = int(os.environ.get("TQEX_STRING_LUT_AB_DEVICE", "-1"))
        if device >= 0 and not torch.cuda.is_available():
            self.skipTest("CUDA is not available")
        category_count = 128
        row_count = 100_000
        categories = [
            f"category-{index:03d}-".encode() + b"x" * 48
            for index in range(category_count)
        ]
        values = [categories[index % category_count] for index in range(row_count)]
        row_ids = list(range(row_count))
        _, dictionary, _ = self._create_state(
            max_rows=row_count,
            max_unique=category_count,
            max_bytes=sum(map(len, values)),
            max_live=1 << 30,
            device=device,
        )
        batch, row_slot, string_slot = self._create_batch(
            row_ids, values, device=device
        )
        state = None
        try:
            self._update(dictionary, batch, row_slot, string_slot)
            self._finalize(dictionary, expected_rows=row_count)
            self._attach(dictionary, batch, row_slot, string_slot)
            state, literal_buffer = self._make_string_state(
                3, 4, b"ory-017", device=device
            )
            status, used_lut, detail = self._evaluate_dictionary_predicate(
                state, dictionary, batch, string_slot, 1 << 20
            )
            self.assertEqual(status, 0, detail)
            self.assertEqual(used_lut, 1)
            expected = self._selection(batch)
            raw_samples = []
            lut_samples = []
            error = ctypes.create_string_buffer(ERROR_CAPACITY)
            for _ in range(7):
                self._reset_selection(batch)
                if device >= 0:
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                status = self.library.tqex_string_state_evaluate_batch(
                    state, batch, string_slot, error, len(error)
                )
                if device >= 0:
                    torch.cuda.synchronize(device)
                raw_samples.append(time.perf_counter() - started)
                self.assertEqual(status, 0, error.value.decode())
                self.assertEqual(self._selection(batch), expected)

                self._reset_selection(batch)
                if device >= 0:
                    torch.cuda.synchronize(device)
                started = time.perf_counter()
                status, used_lut, detail = self._evaluate_dictionary_predicate(
                    state, dictionary, batch, string_slot, 1 << 20
                )
                if device >= 0:
                    torch.cuda.synchronize(device)
                lut_samples.append(time.perf_counter() - started)
                self.assertEqual(status, 0, detail)
                self.assertEqual(used_lut, 1)
                self.assertEqual(self._selection(batch), expected)
            raw_median = statistics.median(raw_samples)
            lut_median = statistics.median(lut_samples)
            print(
                "string_predicate_lut_ab "
                f"device={device} "
                f"rows={row_count} categories={category_count} "
                f"raw_ms={raw_median * 1000:.3f} "
                f"warm_lut_ms={lut_median * 1000:.3f} "
                f"speedup={raw_median / lut_median:.3f}x"
            )
            _ = literal_buffer
        finally:
            if state:
                self.library.tqex_string_state_destroy(state)
            self.library.tqex_batch_destroy(batch)
            self.library.tqex_string_dictionary_state_destroy(dictionary)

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
        # Encoding, exact deduplication and category gathering stay on the
        # device. Only the finished unique-category TCR may be mirrored after
        # the optional persistent and finalize-overlap budgets admit it.
        encoding_region, mirror_and_publication = finalize_region.split(
            "at::Tensor host_offsets;", 1)
        mirror_region, publication_region = mirror_and_publication.split(
            "state->sorted_row_ids =", 1)
        self.assertNotIn("to(at::kCPU)", encoding_region)
        self.assertNotIn("to(at::kCPU)", publication_region)
        self.assertIn("ExactLexEncode(valid_strings)", encoding_region)
        self.assertIn("auto categories = GatherStrings(", encoding_region)
        self.assertIn("exact.representatives", encoding_region)
        self.assertEqual(
            [line.strip() for line in mirror_region.splitlines()
             if "to(at::kCPU)" in line],
            ["host_offsets = categories.offsets.to(at::kCPU).contiguous();",
             "host_bytes = categories.bytes.to(at::kCPU).contiguous();"],
        )
        self.assertRegex(
            mirror_region,
            r"if \(mirror_bytes <= state->host_category_mirror_budget &&\s*"
            r"mirror_peak <= state->max_live_payload_bytes &&\s*"
            r"SaturatingAdd\(final_payload, mirror_bytes\) <=\s*"
            r"state->max_live_payload_bytes\) \{\s*"
            r"RecordAdmittedPeak\(state, mirror_peak\);",
        )
        self.assertLess(
            mirror_region.index("RecordAdmittedPeak(state, mirror_peak);"),
            mirror_region.index("to(at::kCPU)"),
        )
        self.assertIn("state->host_category_mirror_budget > 0", mirror_region)
        self.assertIn("SaturatingAdd(finalize_peak, mirror_bytes)", mirror_region)
        self.assertIn("host_offsets = categories.offsets;", mirror_region)
        self.assertIn("host_bytes = categories.bytes;", mirror_region)
        self.assertIn("state->host_category_mirror_owned_bytes = host_owned_bytes;", publication_region)
        self.assertIn("SaturatingAdd(payload, state->host_category_mirror_owned_bytes)", source)
        # Runtime host_category_mirror tests complement these placement guards:
        # CPU alias ownership, CUDA budget 0/D-1/D, overlap rejection, exact
        # binary/NULL bytes, export lifetime and no warm payload growth.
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
