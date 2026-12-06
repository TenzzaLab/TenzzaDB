#!/usr/bin/env python3
"""Q41/Q42-like A/B for native two-key GROUP BY COUNT Top-N windows."""

import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256


class NumericRange(ctypes.Structure):
    _fields_ = [
        ("min_value", ctypes.c_int64),
        ("max_value", ctypes.c_int64),
        ("nullable", ctypes.c_int32),
    ]


class WindowSpec(ctypes.Structure):
    _fields_ = [
        ("key_slots", ctypes.c_int32 * 2),
        ("key_scalar_types", ctypes.c_int32 * 2),
        ("key_min_values", ctypes.c_int64 * 2),
        ("key_max_values", ctypes.c_int64 * 2),
        ("key_nullable", ctypes.c_int32 * 2),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class WindowRow(ctypes.Structure):
    _fields_ = [
        ("key0", ctypes.c_int64),
        ("key1", ctypes.c_int64),
        ("count", ctypes.c_int64),
        ("key0_valid", ctypes.c_int64),
        ("key1_valid", ctypes.c_int64),
    ]


class GroupedAggregateSpec(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("scalar_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
    ]


class GroupedTopNSpec(ctypes.Structure):
    _fields_ = [
        ("aggregate_index", ctypes.c_int32),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("active_group_count", ctypes.c_int64),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
    ]


class GroupedAggregateResult(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("value_kind", ctypes.c_int32),
        ("spec_index", ctypes.c_int32),
        ("group_index", ctypes.c_int64),
        ("int64_value", ctypes.c_int64),
        ("double_value", ctypes.c_double),
        ("int128_lower", ctypes.c_uint64),
        ("int128_upper", ctypes.c_int64),
        ("error", ctypes.c_char * ERROR_CAPACITY),
    ]


def bind(lib):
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
    lib.tqex_batch_truncate_columns.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_batch_truncate_columns.restype = ctypes.c_int32
    lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]

    lib.tqex_numeric_pair_count_window_export_ordered.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(WindowSpec),
        ctypes.POINTER(WindowRow),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_numeric_pair_count_window_export_ordered.restype = ctypes.c_int32

    lib.tqex_composite_group_key_state_create_packed_numeric.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(NumericRange),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_composite_group_key_state_create_packed_numeric.restype = ctypes.c_int32
    lib.tqex_composite_group_key_state_encode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_composite_group_key_state_encode_batch.restype = ctypes.c_int32
    lib.tqex_composite_group_key_active_group_count.argtypes = [ctypes.c_void_p]
    lib.tqex_composite_group_key_active_group_count.restype = ctypes.c_int64
    lib.tqex_composite_group_key_state_export_selected_dense_component.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_composite_group_key_state_export_selected_dense_component.restype = (
        ctypes.c_int32
    )
    lib.tqex_composite_group_key_state_destroy.argtypes = [ctypes.c_void_p]

    lib.tqex_grouped_aggregate_state_create.argtypes = [
        ctypes.POINTER(GroupedAggregateSpec),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_grouped_aggregate_state_create.restype = ctypes.c_int32
    lib.tqex_grouped_aggregate_state_update_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_grouped_aggregate_state_update_batch.restype = ctypes.c_int32
    lib.tqex_grouped_aggregate_state_select_topn_group_ids.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(GroupedTopNSpec),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_grouped_aggregate_state_select_topn_group_ids.restype = ctypes.c_int32
    lib.tqex_grouped_aggregate_state_finalize_selected.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(GroupedAggregateResult),
        ctypes.c_int64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_grouped_aggregate_state_finalize_selected.restype = ctypes.c_int32
    lib.tqex_grouped_aggregate_state_destroy.argtypes = [ctypes.c_void_p]


def check(status, error, operation):
    if status != 0:
        raise RuntimeError(f"{operation}: {error.value.decode(errors='replace')}")


def add_column(lib, batch, tensor, scalar_type):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    slot = ctypes.c_int32(-1)
    check(
        lib.tqex_batch_add_column(
            batch,
            ctypes.c_void_p(tensor.data_ptr()),
            scalar_type,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        ),
        error,
        "add numeric column",
    )
    return slot.value


def make_batch(lib, rows, cardinality, shape, device_index):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    batch = ctypes.c_void_p()
    check(
        lib.tqex_batch_create(rows, device_index, ctypes.byref(batch), error, len(error)),
        error,
        "batch create",
    )
    group = torch.arange(rows, dtype=torch.int64).remainder_(cardinality)
    group[: rows // 5] = 0
    group[rows // 5 : 3 * rows // 10] = 1
    group[3 * rows // 10 : 7 * rows // 20] = 2
    if shape == "q41":
        key0 = torch.div(group, 31, rounding_mode="floor").to(torch.int64)
        key1 = group.remainder(31).to(torch.int32)
        scalar_types = (2, 1)
        minima = (0, 0)
        maxima = ((cardinality - 1) // 31, 30)
    else:
        key0 = torch.div(group, 100, rounding_mode="floor").to(torch.int32)
        key1 = group.remainder(100).to(torch.int32)
        scalar_types = (1, 1)
        minima = (0, 0)
        maxima = ((cardinality - 1) // 100, 99)
    slots = (
        add_column(lib, batch, key0, scalar_types[0]),
        add_column(lib, batch, key1, scalar_types[1]),
    )
    return batch, slots, scalar_types, minima, maxima


def run_once(lib, batch, slots, scalar_types, minima, maxima, limit, offset):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    spec = WindowSpec(
        (ctypes.c_int32 * 2)(*slots),
        (ctypes.c_int32 * 2)(*scalar_types),
        (ctypes.c_int64 * 2)(*minima),
        (ctypes.c_int64 * 2)(*maxima),
        (ctypes.c_int32 * 2)(0, 0),
        1,
        0,
        limit,
        offset,
    )
    rows = (WindowRow * limit)()
    written = ctypes.c_int64(-1)
    check(
        lib.tqex_numeric_pair_count_window_export_ordered(
            batch,
            ctypes.byref(spec),
            rows,
            limit,
            ctypes.byref(written),
            error,
            len(error),
        ),
        error,
        "one-shot pair COUNT window",
    )
    return [
        (rows[index].key0, rows[index].key1, rows[index].count)
        for index in range(written.value)
    ]


def run_generic(
    lib, batch, slots, scalar_types, minima, maxima, device_index, limit, offset
):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    key_state = ctypes.c_void_p()
    aggregate_state = ctypes.c_void_p()
    try:
        types = (ctypes.c_int32 * 2)(*scalar_types)
        ranges = (NumericRange * 2)(
            NumericRange(minima[0], maxima[0], 0),
            NumericRange(minima[1], maxima[1], 0),
        )
        check(
            lib.tqex_composite_group_key_state_create_packed_numeric(
                types,
                ranges,
                2,
                device_index,
                ctypes.byref(key_state),
                error,
                len(error),
            ),
            error,
            "generic composite create",
        )
        key_slots = (ctypes.c_int32 * 2)(*slots)
        group_slot = ctypes.c_int32(-1)
        check(
            lib.tqex_composite_group_key_state_encode_batch(
                key_state,
                batch,
                key_slots,
                2,
                ctypes.byref(group_slot),
                error,
                len(error),
            ),
            error,
            "generic composite encode",
        )
        group_count = lib.tqex_composite_group_key_active_group_count(key_state)
        aggregate_spec = GroupedAggregateSpec(1, 1, -1)
        check(
            lib.tqex_grouped_aggregate_state_create(
                ctypes.byref(aggregate_spec),
                1,
                group_count,
                2,
                device_index,
                ctypes.byref(aggregate_state),
                error,
                len(error),
            ),
            error,
            "generic COUNT create",
        )
        check(
            lib.tqex_grouped_aggregate_state_update_batch(
                aggregate_state,
                -1,
                batch,
                group_slot.value,
                -1,
                error,
                len(error),
            ),
            error,
            "generic COUNT update",
        )
        topn = GroupedTopNSpec(0, 1, 0, group_count, limit, offset)
        ids = (ctypes.c_int64 * limit)()
        written = ctypes.c_int64(-1)
        check(
            lib.tqex_grouped_aggregate_state_select_topn_group_ids(
                aggregate_state,
                ctypes.byref(topn),
                ids,
                limit,
                ctypes.byref(written),
                error,
                len(error),
            ),
            error,
            "generic COUNT Top-N",
        )
        count_results = (GroupedAggregateResult * written.value)()
        check(
            lib.tqex_grouped_aggregate_state_finalize_selected(
                aggregate_state,
                ids,
                written.value,
                count_results,
                written.value,
                error,
                len(error),
            ),
            error,
            "generic COUNT finalize",
        )
        key_outputs = []
        for component in range(2):
            values = (ctypes.c_int64 * written.value)()
            validity = (ctypes.c_uint8 * written.value)()
            exported = ctypes.c_int64(-1)
            check(
                lib.tqex_composite_group_key_state_export_selected_dense_component(
                    key_state,
                    component,
                    ids,
                    written.value,
                    values,
                    validity,
                    written.value,
                    ctypes.byref(exported),
                    error,
                    len(error),
                ),
                error,
                "generic key export",
            )
            key_outputs.append(values)
        return [
            (
                key_outputs[0][index],
                key_outputs[1][index],
                count_results[index].int64_value,
            )
            for index in range(written.value)
        ]
    finally:
        if aggregate_state:
            lib.tqex_grouped_aggregate_state_destroy(aggregate_state)
        if key_state:
            lib.tqex_composite_group_key_state_destroy(key_state)
        check(
            lib.tqex_batch_truncate_columns(batch, 2, error, len(error)),
            error,
            "batch truncate",
        )


def measure(operation, warmups, repeats):
    for _ in range(warmups):
        operation()
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        samples.append((time.perf_counter() - started) * 1000.0)
    return result, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--shape", choices=("q41", "q42"), default="q41")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--cardinality", type=int)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    cardinality = args.cardinality or (65_536 if args.shape == "q41" else 20_000)
    offset = 100 if args.shape == "q41" else 10_000
    limit = 10
    if cardinality <= offset + limit:
        raise SystemExit("cardinality must exceed limit+offset")

    lib = ctypes.CDLL(str(LIBRARY))
    bind(lib)
    device_index = 0 if args.device == "cuda" else -1
    batch, slots, scalar_types, minima, maxima = make_batch(
        lib, args.rows, cardinality, args.shape, device_index
    )
    try:
        generic_result, generic_ms = measure(
            lambda: run_generic(
                lib,
                batch,
                slots,
                scalar_types,
                minima,
                maxima,
                device_index,
                limit,
                offset,
            ),
            args.warmups,
            args.repeats,
        )
        once_result, once_ms = measure(
            lambda: run_once(
                lib,
                batch,
                slots,
                scalar_types,
                minima,
                maxima,
                limit,
                offset,
            ),
            args.warmups,
            args.repeats,
        )
        if sorted(row[2] for row in generic_result) != sorted(
            row[2] for row in once_result
        ):
            raise RuntimeError(
                f"COUNT window mismatch: generic={generic_result}, once={once_result}"
            )
        generic_median = statistics.median(generic_ms)
        once_median = statistics.median(once_ms)
        print(
            json.dumps(
                {
                    "device": args.device,
                    "shape": args.shape,
                    "rows": args.rows,
                    "cardinality": cardinality,
                    "limit": limit,
                    "offset": offset,
                    "warmups": args.warmups,
                    "repeats": args.repeats,
                    "generic_ms": generic_ms,
                    "one_shot_ms": once_ms,
                    "generic_median_ms": generic_median,
                    "one_shot_median_ms": once_median,
                    "speedup": generic_median / once_median,
                    "top_counts": [row[2] for row in once_result],
                },
                indent=2,
            )
        )
    finally:
        lib.tqex_batch_destroy(batch)


if __name__ == "__main__":
    main()
