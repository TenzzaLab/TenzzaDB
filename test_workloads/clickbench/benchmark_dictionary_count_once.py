#!/usr/bin/env python3
"""Micro A/B for authoritative VARCHAR GROUP BY COUNT(*) Top-N."""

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


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class CountOrderSpec(ctypes.Structure):
    _fields_ = [("descending", ctypes.c_int32), ("nulls_first", ctypes.c_int32)]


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
    lib.tqex_batch_attach_dictionary_domain.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(DictionaryDomain),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
    lib.tqex_batch_truncate_columns.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_batch_truncate_columns.restype = ctypes.c_int32
    lib.tqex_batch_destroy.argtypes = [ctypes.c_void_p]
    lib.tqex_dictionary_count_once_export_ordered_window.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(CountOrderSpec),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_dictionary_count_once_export_ordered_window.restype = ctypes.c_int32
    lib.tqex_group_key_state_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_group_key_state_create.restype = ctypes.c_int32
    lib.tqex_group_key_state_encode_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tqex_group_key_state_encode_batch.restype = ctypes.c_int32
    lib.tqex_group_key_active_group_count.argtypes = [ctypes.c_void_p]
    lib.tqex_group_key_active_group_count.restype = ctypes.c_int64
    lib.tqex_group_key_state_destroy.argtypes = [ctypes.c_void_p]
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


def make_batch(lib, rows, cardinality, device_index):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    batch = ctypes.c_void_p()
    check(
        lib.tqex_batch_create(rows, device_index, ctypes.byref(batch), error, len(error)),
        error,
        "batch create",
    )
    offsets = torch.zeros(rows + 1, dtype=torch.int64)
    validity = torch.ones(rows, dtype=torch.uint8)
    codes = torch.arange(rows, dtype=torch.int32).remainder_(cardinality)
    codes[: rows // 5] = 1
    codes[rows // 5 : 3 * rows // 10] = 2
    codes[3 * rows // 10 : 7 * rows // 20] = 3
    slot = ctypes.c_int32(-1)
    check(
        lib.tqex_batch_add_string_column(
            batch,
            ctypes.cast(offsets.data_ptr(), ctypes.POINTER(ctypes.c_int64)),
            None,
            0,
            ctypes.cast(validity.data_ptr(), ctypes.POINTER(ctypes.c_uint8)),
            None,
            ctypes.byref(slot),
            error,
            len(error),
        ),
        error,
        "add string",
    )
    domain = DictionaryDomain(91001, cardinality, 2)
    check(
        lib.tqex_batch_attach_dictionary_domain(
            batch,
            slot.value,
            ctypes.cast(codes.data_ptr(), ctypes.POINTER(ctypes.c_int32)),
            rows,
            ctypes.byref(domain),
            error,
            len(error),
        ),
        error,
        "attach dictionary",
    )
    return batch, slot.value


def run_one_shot(lib, batch, slot):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    spec = CountOrderSpec(1, 0)
    codes = (ctypes.c_int32 * 10)()
    validity = (ctypes.c_uint8 * 10)()
    counts = (ctypes.c_int64 * 10)()
    written = ctypes.c_int64(-1)
    check(
        lib.tqex_dictionary_count_once_export_ordered_window(
            batch,
            slot,
            ctypes.byref(spec),
            10,
            0,
            codes,
            validity,
            counts,
            10,
            ctypes.byref(written),
            error,
            len(error),
        ),
        error,
        "one-shot COUNT",
    )
    return [counts[index] for index in range(written.value)]


def run_persistent(lib, batch, slot, device_index):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    key_state = ctypes.c_void_p()
    aggregate_state = ctypes.c_void_p()
    try:
        check(
            lib.tqex_group_key_state_create(
                6, device_index, ctypes.byref(key_state), error, len(error)
            ),
            error,
            "group key create",
        )
        group_slot = ctypes.c_int32(-1)
        check(
            lib.tqex_group_key_state_encode_batch(
                key_state,
                batch,
                slot,
                ctypes.byref(group_slot),
                error,
                len(error),
            ),
            error,
            "group key encode",
        )
        group_count = lib.tqex_group_key_active_group_count(key_state)
        spec = GroupedAggregateSpec(1, 1, -1)
        check(
            lib.tqex_grouped_aggregate_state_create(
                ctypes.byref(spec),
                1,
                group_count,
                2,
                device_index,
                ctypes.byref(aggregate_state),
                error,
                len(error),
            ),
            error,
            "aggregate create",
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
            "aggregate update",
        )
        topn = GroupedTopNSpec(0, 1, 0, group_count, 10, 0)
        group_ids = (ctypes.c_int64 * 10)()
        written = ctypes.c_int64(-1)
        check(
            lib.tqex_grouped_aggregate_state_select_topn_group_ids(
                aggregate_state,
                ctypes.byref(topn),
                group_ids,
                10,
                ctypes.byref(written),
                error,
                len(error),
            ),
            error,
            "aggregate top-N",
        )
        results = (GroupedAggregateResult * written.value)()
        check(
            lib.tqex_grouped_aggregate_state_finalize_selected(
                aggregate_state,
                group_ids,
                written.value,
                results,
                written.value,
                error,
                len(error),
            ),
            error,
            "aggregate selected finalize",
        )
        return [results[index].int64_value for index in range(written.value)]
    finally:
        if aggregate_state:
            lib.tqex_grouped_aggregate_state_destroy(aggregate_state)
        if key_state:
            lib.tqex_group_key_state_destroy(key_state)
        check(
            lib.tqex_batch_truncate_columns(batch, 1, error, len(error)),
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
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--cardinality", type=int, default=65_536)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    lib = ctypes.CDLL(str(LIBRARY))
    bind(lib)
    device_index = 0 if args.device == "cuda" else -1
    batch, slot = make_batch(lib, args.rows, args.cardinality, device_index)
    try:
        persistent_result, persistent_ms = measure(
            lambda: run_persistent(lib, batch, slot, device_index),
            args.warmups,
            args.repeats,
        )
        once_result, once_ms = measure(
            lambda: run_one_shot(lib, batch, slot), args.warmups, args.repeats
        )
        if sorted(persistent_result, reverse=True) != sorted(once_result, reverse=True):
            raise RuntimeError(
                f"result mismatch: persistent={persistent_result}, once={once_result}"
            )
        persistent_median = statistics.median(persistent_ms)
        once_median = statistics.median(once_ms)
        print(
            json.dumps(
                {
                    "device": args.device,
                    "rows": args.rows,
                    "cardinality": args.cardinality,
                    "warmups": args.warmups,
                    "repeats": args.repeats,
                    "persistent_ms": persistent_ms,
                    "one_shot_ms": once_ms,
                    "persistent_median_ms": persistent_median,
                    "one_shot_median_ms": once_median,
                    "speedup": persistent_median / once_median,
                    "top_counts": once_result,
                },
                indent=2,
            )
        )
    finally:
        lib.tqex_batch_destroy(batch)


if __name__ == "__main__":
    main()
