# SPDX-License-Identifier: Apache-2.0
import ctypes
import os
import sys
from pathlib import Path

import pytest
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIBRARY_NAME = (
    "tqex_libtorch.dll"
    if sys.platform == "win32"
    else "libtqex_libtorch.dylib"
    if sys.platform == "darwin"
    else "libtqex_libtorch.so"
)
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / LIBRARY_NAME
ERROR_CAPACITY = 256
INT64_MAX = (1 << 63) - 1


class ScalarType:
    INT32 = 1
    INT64 = 2
    BOOL = 5
    STRING = 6


class ValidationMode:
    PROVEN = 1
    RUNTIME_EXACT = 2


class RepresentativeState(ctypes.Structure):
    pass


class RepresentativeSelectedExport(ctypes.Structure):
    pass


class RepresentativeSelectedComponentView(ctypes.Structure):
    _fields_ = [
        ("scalar_type", ctypes.c_int32),
        ("values", ctypes.POINTER(ctypes.c_int64)),
        ("offsets", ctypes.POINTER(ctypes.c_int64)),
        ("bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("validity", ctypes.POINTER(ctypes.c_uint8)),
        ("row_count", ctypes.c_int64),
        ("byte_count", ctypes.c_int64),
    ]


def _error():
    return ctypes.create_string_buffer(ERROR_CAPACITY)


def _resolve_library():
    configured = os.environ.get("TQEX_LIBTORCH_LIBRARY")
    candidate = Path(configured) if configured else DEFAULT_LIBRARY
    if candidate.exists():
        return candidate
    if os.environ.get("TQEX_TEST_LIBTORCH_REQUIRED") == "1":
        raise FileNotFoundError(candidate)
    pytest.skip(f"LibTorch backend is not built: {candidate}")


@pytest.fixture(scope="module")
def library():
    lib = ctypes.CDLL(str(_resolve_library()))
    lib.tqex_representative_payload_c_api_version.restype = ctypes.c_uint32
    lib.tqex_representative_payload_backend_available.argtypes = [
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_backend_available.restype = ctypes.c_int32
    lib.tqex_representative_payload_state_create_bounded.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.POINTER(RepresentativeState)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_state_create_bounded.restype = ctypes.c_int32
    lib.tqex_representative_payload_state_capture_batch.argtypes = [
        ctypes.POINTER(RepresentativeState),
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_state_capture_batch.restype = ctypes.c_int32
    lib.tqex_representative_payload_state_finalize_validation.argtypes = [
        ctypes.POINTER(RepresentativeState),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_state_finalize_validation.restype = ctypes.c_int32
    for name in (
        "tqex_representative_payload_active_group_count",
        "tqex_representative_payload_current_string_bytes",
        "tqex_representative_payload_current_live_payload_bytes",
        "tqex_representative_payload_peak_live_payload_bytes",
    ):
        function = getattr(lib, name)
        function.argtypes = [ctypes.POINTER(RepresentativeState)]
        function.restype = ctypes.c_int64
    lib.tqex_representative_payload_state_export_dense_component.argtypes = [
        ctypes.POINTER(RepresentativeState),
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_state_export_dense_component.restype = ctypes.c_int32
    lib.tqex_representative_payload_state_export_dense_string_component.argtypes = [
        ctypes.POINTER(RepresentativeState),
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_state_export_dense_string_component.restype = ctypes.c_int32
    lib.tqex_representative_payload_state_export_selected.argtypes = [
        ctypes.POINTER(RepresentativeState),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.POINTER(RepresentativeSelectedExport)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_state_export_selected.restype = ctypes.c_int32
    lib.tqex_representative_payload_selected_export_component_view.argtypes = [
        ctypes.POINTER(RepresentativeSelectedExport),
        ctypes.c_int32,
        ctypes.POINTER(RepresentativeSelectedComponentView),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_representative_payload_selected_export_component_view.restype = (
        ctypes.c_int32
    )
    lib.tqex_representative_payload_selected_export_destroy.argtypes = [
        ctypes.POINTER(RepresentativeSelectedExport)
    ]
    lib.tqex_representative_payload_state_destroy.argtypes = [
        ctypes.POINTER(RepresentativeState)
    ]

    lib.tqex_batch_create.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_batch_create.restype = ctypes.c_int32
    lib.tqex_batch_add_column.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_batch_add_column.restype = ctypes.c_int32
    lib.tqex_batch_add_string_column.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_batch_add_string_column.restype = ctypes.c_int32
    lib.tqex_batch_intersect_selection_bool_slot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
    lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
    return lib


def _assert_ok(status, error):
    assert status == 0, error.value.decode("utf-8", errors="replace")


def _create_state(library, scalar_types, mode, device_index=-1, **bounds):
    type_array = (ctypes.c_int32 * len(scalar_types))(*scalar_types)
    state = ctypes.POINTER(RepresentativeState)()
    error = _error()
    status = library.tqex_representative_payload_state_create_bounded(
        type_array,
        len(scalar_types),
        mode,
        device_index,
        bounds.get("max_groups", 1024),
        bounds.get("max_string_bytes", 1 << 20),
        bounds.get("max_live_payload_bytes", 1 << 30),
        ctypes.byref(state),
        error,
        len(error),
    )
    _assert_ok(status, error)
    return state


def _add_numeric(library, batch, values, scalar_type, validity=None):
    ctype = {
        ScalarType.INT32: ctypes.c_int32,
        ScalarType.INT64: ctypes.c_int64,
        ScalarType.BOOL: ctypes.c_uint8,
    }[scalar_type]
    data = (ctype * len(values))(*values)
    validity_data = (
        (ctypes.c_uint8 * len(validity))(*validity)
        if validity is not None
        else None
    )
    slot = ctypes.c_int32(-1)
    error = _error()
    _assert_ok(
        library.tqex_batch_add_column(
            batch,
            ctypes.cast(data, ctypes.c_void_p),
            scalar_type,
            validity_data,
            ctypes.byref(slot),
            error,
            len(error),
        ),
        error,
    )
    return slot.value


def _add_strings(library, batch, values, validity=None):
    encoded = [value if value is not None else b"" for value in values]
    offsets = [0]
    for value in encoded:
        offsets.append(offsets[-1] + len(value))
    byte_values = b"".join(encoded)
    offset_data = (ctypes.c_int64 * len(offsets))(*offsets)
    byte_data = (
        (ctypes.c_uint8 * len(byte_values)).from_buffer_copy(byte_values)
        if byte_values
        else None
    )
    if validity is None:
        validity = [0 if value is None else 1 for value in values]
    validity_data = (ctypes.c_uint8 * len(validity))(*validity)
    slot = ctypes.c_int32(-1)
    error = _error()
    _assert_ok(
        library.tqex_batch_add_string_column(
            batch,
            offset_data,
            byte_data,
            len(byte_values),
            validity_data,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        ),
        error,
    )
    return slot.value


def _make_batch(library, device_index, columns, selection=None):
    row_count = len(columns[0][1])
    batch = ctypes.c_void_p()
    error = _error()
    _assert_ok(
        library.tqex_batch_create(
            row_count, device_index, ctypes.byref(batch), error, len(error)
        ),
        error,
    )
    slots = []
    for scalar_type, values, validity in columns:
        if scalar_type == ScalarType.STRING:
            slots.append(_add_strings(library, batch, values, validity))
        else:
            slots.append(
                _add_numeric(library, batch, values, scalar_type, validity)
            )
    if selection is not None:
        selector = _add_numeric(
            library, batch, selection, ScalarType.BOOL, [1] * row_count
        )
        error = _error()
        _assert_ok(
            library.tqex_batch_intersect_selection_bool_slot(
                batch, selector, error, len(error)
            ),
            error,
        )
    return batch, slots


def _capture(library, state, batch, group_slot, payload_slots, active, allowance=INT64_MAX):
    slot_array = (ctypes.c_int32 * len(payload_slots))(*payload_slots)
    error = _error()
    status = library.tqex_representative_payload_state_capture_batch(
        state,
        batch,
        group_slot,
        slot_array,
        len(payload_slots),
        active,
        allowance,
        error,
        len(error),
    )
    return status, error.value.decode("utf-8", errors="replace")


def _finalize(library, state):
    error = _error()
    status = library.tqex_representative_payload_state_finalize_validation(
        state, error, len(error)
    )
    return status, error.value.decode("utf-8", errors="replace")


def _export_numeric(library, state, component, count):
    values = (ctypes.c_int64 * count)()
    validity = (ctypes.c_uint8 * count)()
    written = ctypes.c_int64(-1)
    error = _error()
    _assert_ok(
        library.tqex_representative_payload_state_export_dense_component(
            state,
            component,
            0,
            values,
            validity,
            count,
            ctypes.byref(written),
            error,
            len(error),
        ),
        error,
    )
    return list(values)[: written.value], list(validity)[: written.value]


def _export_strings(library, state, component, count, byte_capacity=4096):
    offsets = (ctypes.c_int64 * (count + 1))()
    byte_values = (ctypes.c_uint8 * byte_capacity)()
    validity = (ctypes.c_uint8 * count)()
    offsets_written = ctypes.c_int64(-1)
    bytes_written = ctypes.c_int64(-1)
    error = _error()
    _assert_ok(
        library.tqex_representative_payload_state_export_dense_string_component(
            state,
            component,
            0,
            offsets,
            count + 1,
            byte_values,
            byte_capacity,
            validity,
            count,
            ctypes.byref(offsets_written),
            ctypes.byref(bytes_written),
            error,
            len(error),
        ),
        error,
    )
    row_count = offsets_written.value - 1
    raw = bytes(byte_values[: bytes_written.value])
    decoded = [
        raw[offsets[index] : offsets[index + 1]] for index in range(row_count)
    ]
    return decoded, list(validity)[:row_count]


def _export_selected(
    library,
    state,
    selected_dense_ids,
    *,
    max_string_bytes=1 << 20,
    max_live_payload_bytes=1 << 30,
):
    selected = (
        (ctypes.c_int64 * len(selected_dense_ids))(*selected_dense_ids)
        if selected_dense_ids
        else None
    )
    exported = ctypes.POINTER(RepresentativeSelectedExport)()
    error = _error()
    status = library.tqex_representative_payload_state_export_selected(
        state,
        selected,
        len(selected_dense_ids),
        max_string_bytes,
        max_live_payload_bytes,
        ctypes.byref(exported),
        error,
        len(error),
    )
    if status != 0:
        return status, error.value.decode("utf-8", errors="replace"), None
    components = []
    try:
        component = 0
        while True:
            view = RepresentativeSelectedComponentView()
            error = _error()
            status = (
                library.tqex_representative_payload_selected_export_component_view(
                    exported, component, ctypes.byref(view), error, len(error)
                )
            )
            if status != 0:
                detail = error.value.decode("utf-8", errors="replace")
                if "out of range" in detail:
                    break
                raise AssertionError(detail)
            validity = [view.validity[index] for index in range(view.row_count)]
            if view.scalar_type == ScalarType.STRING:
                offsets = [view.offsets[index] for index in range(view.row_count + 1)]
                raw = bytes(view.bytes[index] for index in range(view.byte_count))
                values = [
                    raw[offsets[index] : offsets[index + 1]]
                    for index in range(view.row_count)
                ]
            else:
                values = [view.values[index] for index in range(view.row_count)]
            components.append((values, validity))
            component += 1
    finally:
        library.tqex_representative_payload_selected_export_destroy(exported)
    return 0, "", components


def test_public_version_and_cpu_backend(library):
    assert library.tqex_representative_payload_c_api_version() == 2
    error = _error()
    assert (
        library.tqex_representative_payload_backend_available(
            -1, error, len(error)
        )
        == 1
    ), error.value.decode()


def test_extension_loader_requires_selected_export_v2_symbols():
    header = (
        PROJECT_ROOT / "native" / "include" / "tqex_representative_payload_c_api.h"
    ).read_text(encoding="utf-8")
    loader_sources = [
        PROJECT_ROOT
        / "duckdb_extension"
        / "src"
        / "tqex"
        / "native_aggregate_backend.cpp",
        *sorted(
            (PROJECT_ROOT / "duckdb_extension" / "src" / "runtime").glob(
                "c_abi_bridge*.cpp"
            )
        ),
    ]
    loader = "\n".join(
        path.read_text(encoding="utf-8") for path in loader_sources if path.is_file()
    )
    assert "TQEX_REPRESENTATIVE_PAYLOAD_C_API_VERSION 2u" in header
    for symbol in (
        "tqex_representative_payload_state_export_selected",
        "tqex_representative_payload_selected_export_component_view",
        "tqex_representative_payload_selected_export_destroy",
    ):
        assert f'"{symbol}"' in loader
    required = loader[
        loader.index("!representative_payload_export_selected") :
        loader.index("representative payload TQEX C API symbols")
    ]
    assert "!representative_payload_selected_export_component_view" in required
    assert "!representative_payload_selected_export_destroy" in required


def test_numeric_first_discovery_selection_and_cross_morsel(library):
    state = _create_state(
        library,
        [ScalarType.INT32, ScalarType.INT64, ScalarType.BOOL],
        ValidationMode.RUNTIME_EXACT,
    )
    batches = []
    try:
        first, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 0, 1, 1], None),
                (ScalarType.INT32, [999, 10, 20, 20], None),
                (ScalarType.INT64, [999, 100, 0, 0], [1, 1, 0, 0]),
                (ScalarType.BOOL, [0, 1, 0, 0], None),
            ],
            selection=[0, 1, 1, 1],
        )
        batches.append(first)
        status, detail = _capture(library, state, first, slots[0], slots[1:], 2)
        assert status == 0, detail

        second, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 2, 2], None),
                (ScalarType.INT32, [10, 30, 30], None),
                (ScalarType.INT64, [100, -7, -7], None),
                (ScalarType.BOOL, [1, 1, 1], None),
            ],
        )
        batches.append(second)
        status, detail = _capture(library, state, second, slots[0], slots[1:], 3)
        assert status == 0, detail
        assert _finalize(library, state) == (0, "")
        assert library.tqex_representative_payload_active_group_count(state) == 3
        assert _export_numeric(library, state, 0, 3) == ([10, 20, 30], [1, 1, 1])
        assert _export_numeric(library, state, 1, 3) == ([100, 0, -7], [1, 0, 1])
        assert _export_numeric(library, state, 2, 3) == ([1, 0, 1], [1, 1, 1])
    finally:
        for batch in batches:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def test_raw_varchar_null_empty_and_embedded_bytes(library):
    state = _create_state(
        library,
        [ScalarType.STRING],
        ValidationMode.RUNTIME_EXACT,
    )
    batch = None
    try:
        batch, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 1, 2, 0], None),
                (
                    ScalarType.STRING,
                    [b"a\x00\xff", b"", None, b"a\x00\xff"],
                    None,
                ),
            ],
        )
        status, detail = _capture(library, state, batch, slots[0], slots[1:], 3)
        assert status == 0, detail
        assert library.tqex_representative_payload_current_string_bytes(state) == 3
        assert _finalize(library, state) == (0, "")
        assert _export_strings(library, state, 0, 3) == (
            [b"a\x00\xff", b"", b""],
            [1, 1, 0],
        )
    finally:
        if batch:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def test_runtime_mismatch_is_deferred_until_finalize(library):
    state = _create_state(
        library, [ScalarType.STRING], ValidationMode.RUNTIME_EXACT
    )
    batch = None
    try:
        batch, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 0], None),
                (ScalarType.STRING, [b"same-prefix-a", b"same-prefix-b"], None),
            ],
        )
        status, detail = _capture(library, state, batch, slots[0], slots[1:], 1)
        assert status == 0, detail
        status, detail = _finalize(library, state)
        assert status == 1
        assert "differs within a dense group" in detail
    finally:
        if batch:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def test_proven_mode_skips_runtime_comparison(library):
    state = _create_state(
        library, [ScalarType.INT64], ValidationMode.PROVEN
    )
    batch = None
    try:
        batch, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 0], None),
                (ScalarType.INT64, [10, 99], None),
            ],
        )
        assert _capture(library, state, batch, slots[0], slots[1:], 1) == (0, "")
        assert _finalize(library, state) == (0, "")
        assert _export_numeric(library, state, 0, 1) == ([10], [1])
    finally:
        if batch:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def test_selected_export_preserves_arbitrary_order_duplicates_and_raw_values(library):
    state = _create_state(
        library,
        [ScalarType.INT64, ScalarType.BOOL, ScalarType.STRING],
        ValidationMode.PROVEN,
    )
    batch = None
    try:
        batch, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 1, 2, 3], None),
                (ScalarType.INT64, [10, 0, 30, 40], [1, 0, 1, 1]),
                (ScalarType.BOOL, [1, 0, 1, 0], None),
                (
                    ScalarType.STRING,
                    [b"a\x00\xff", b"", None, b"tail"],
                    None,
                ),
            ],
        )
        assert _capture(library, state, batch, slots[0], slots[1:], 4) == (0, "")
        assert _finalize(library, state) == (0, "")
        status, detail, components = _export_selected(
            library, state, [3, 0, 2, 1, 2]
        )
        assert (status, detail) == (0, "")
        assert components == [
            ([40, 10, 30, 0, 30], [1, 1, 1, 0, 1]),
            ([0, 1, 1, 0, 1], [1, 1, 1, 1, 1]),
            ([b"tail", b"a\x00\xff", b"", b"", b""], [1, 1, 0, 1, 0]),
        ]
        assert _export_selected(library, state, [])[2] == [
            ([], []),
            ([], []),
            ([], []),
        ]
    finally:
        if batch:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def test_selected_export_bounds_fail_before_publishing_result(library):
    state = _create_state(
        library, [ScalarType.STRING], ValidationMode.PROVEN
    )
    batch = None
    try:
        batch, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 1], None),
                (ScalarType.STRING, [b"alpha", b"beta"], None),
            ],
        )
        assert _capture(library, state, batch, slots[0], slots[1:], 2) == (0, "")
        assert _finalize(library, state) == (0, "")

        status, detail, components = _export_selected(library, state, [2])
        assert status == 1
        assert "outside the active range" in detail
        assert components is None

        status, detail, components = _export_selected(
            library, state, [1, 0], max_string_bytes=8
        )
        assert status == 1
        assert "selected VARCHAR bytes" in detail
        assert components is None

        status, detail, components = _export_selected(
            library, state, [1, 0], max_live_payload_bytes=1
        )
        assert status == 1
        assert "max_live_payload_bytes" in detail
        assert components is None

        assert _export_selected(library, state, [1, 0])[2] == [
            ([b"beta", b"alpha"], [1, 1])
        ]
    finally:
        if batch:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def test_budget_minus_one_rejection_is_preflight_and_state_is_reusable(library):
    state = _create_state(
        library, [ScalarType.STRING], ValidationMode.RUNTIME_EXACT
    )
    batch = None
    try:
        batch, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0, 1], None),
                (ScalarType.STRING, [b"alpha", b"beta"], None),
            ],
        )
        probe = _create_state(
            library, [ScalarType.STRING], ValidationMode.RUNTIME_EXACT
        )
        try:
            assert _capture(library, probe, batch, slots[0], slots[1:], 2) == (0, "")
            exact_peak = library.tqex_representative_payload_peak_live_payload_bytes(probe)
        finally:
            library.tqex_representative_payload_state_destroy(probe)

        status, detail = _capture(
            library, state, batch, slots[0], slots[1:], 2, exact_peak - 1
        )
        assert status == 1
        assert "before mutation" in detail
        assert library.tqex_representative_payload_active_group_count(state) == 0
        assert _capture(
            library, state, batch, slots[0], slots[1:], 2, exact_peak
        ) == (0, "")
        assert _finalize(library, state) == (0, "")
    finally:
        if batch:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def test_string_budget_rejection_leaves_state_reusable(library):
    state = _create_state(
        library,
        [ScalarType.STRING],
        ValidationMode.PROVEN,
        max_string_bytes=3,
    )
    too_large = accepted = None
    try:
        too_large, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0], None),
                (ScalarType.STRING, [b"four"], None),
            ],
        )
        status, detail = _capture(library, state, too_large, slots[0], slots[1:], 1)
        assert status == 1
        assert "max_string_bytes" in detail
        assert library.tqex_representative_payload_active_group_count(state) == 0

        accepted, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0], None),
                (ScalarType.STRING, [b"yes"], None),
            ],
        )
        assert _capture(library, state, accepted, slots[0], slots[1:], 1) == (0, "")
        assert _finalize(library, state) == (0, "")
        assert _export_strings(library, state, 0, 1) == ([b"yes"], [1])
    finally:
        if too_large:
            library.tqex_batch_destroy(too_large)
        if accepted:
            library.tqex_batch_destroy(accepted)
        library.tqex_representative_payload_state_destroy(state)


def test_post_publication_exception_poisons_state(library, monkeypatch):
    state = _create_state(
        library, [ScalarType.INT64], ValidationMode.PROVEN
    )
    batch = None
    try:
        batch, slots = _make_batch(
            library,
            -1,
            [
                (ScalarType.INT64, [0], None),
                (ScalarType.INT64, [10], None),
            ],
        )
        monkeypatch.setenv(
            "TQEX_TEST_REPRESENTATIVE_PAYLOAD_FAULT_AFTER_PUBLICATION", "1"
        )
        status, detail = _capture(library, state, batch, slots[0], slots[1:], 1)
        assert status == 1
        assert "injected" in detail
        monkeypatch.delenv(
            "TQEX_TEST_REPRESENTATIVE_PAYLOAD_FAULT_AFTER_PUBLICATION"
        )
        assert library.tqex_representative_payload_active_group_count(state) == -1
        status, detail = _capture(library, state, batch, slots[0], slots[1:], 1)
        assert status == 1
        assert "poisoned" in detail
    finally:
        if batch:
            library.tqex_batch_destroy(batch)
        library.tqex_representative_payload_state_destroy(state)


def _cuda_backend_available(library):
    if not torch.cuda.is_available():
        return False
    error = _error()
    return (
        library.tqex_representative_payload_backend_available(
            0, error, len(error)
        )
        == 1
    )


def test_cuda_raw_varchar_numeric_parity(library):
    if not _cuda_backend_available(library):
        pytest.skip("CUDA LibTorch backend is not available")
    expected = None
    for device_index in (-1, 0):
        state = _create_state(
            library,
            [ScalarType.INT64, ScalarType.STRING],
            ValidationMode.RUNTIME_EXACT,
            device_index=device_index,
        )
        batch = None
        try:
            batch, slots = _make_batch(
                library,
                device_index,
                [
                    (ScalarType.INT64, [0, 1, 0, 2], None),
                    (ScalarType.INT64, [7, 8, 7, 0], [1, 1, 1, 0]),
                    (
                        ScalarType.STRING,
                        [b"x\x00\xff", b"", b"x\x00\xff", None],
                        None,
                    ),
                ],
            )
            status, detail = _capture(
                library, state, batch, slots[0], slots[1:], 3
            )
            assert status == 0, detail
            assert _finalize(library, state) == (0, "")
            actual = (
                _export_numeric(library, state, 0, 3),
                _export_strings(library, state, 1, 3),
                _export_selected(library, state, [2, 0, 1, 2])[2],
            )
            if expected is None:
                expected = actual
            else:
                assert actual == expected
        finally:
            if batch:
                library.tqex_batch_destroy(batch)
            library.tqex_representative_payload_state_destroy(state)
