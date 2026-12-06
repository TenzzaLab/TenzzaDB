#!/usr/bin/env python3
"""1M resident Q29-like A/B for the dense dictionary grouped window.

The baseline deliberately spells out the current generic tensor flow:
group discovery, COUNT/SUM, grouped string-code MIN, HAVING, AVG ordering, and
the bounded host window. Both paths start from already-resident tensors and
end after the selected code/aggregate window reaches the host; dictionary
string decoding is excluded equally.
"""

import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256
EXACT_LEX = 2


class BatchState(ctypes.Structure):
    pass


class DictionaryDomain(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint64),
        ("cardinality", ctypes.c_int64),
        ("semantics", ctypes.c_int32),
    ]


class WindowSpec(ctypes.Structure):
    _fields_ = [
        ("max_input_rows", ctypes.c_int64),
        ("max_source_length", ctypes.c_int64),
        ("having_count_greater_than", ctypes.c_int64),
        ("limit", ctypes.c_int64),
        ("offset", ctypes.c_int64),
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
        ("selected_inputs_non_null", ctypes.c_int32),
    ]


class WindowRow(ctypes.Structure):
    _fields_ = [
        ("derived_code", ctypes.c_int32),
        ("derived_valid", ctypes.c_int32),
        ("source_min_code", ctypes.c_int32),
        ("source_min_valid", ctypes.c_int32),
        ("count", ctypes.c_int64),
        ("length_sum", ctypes.c_int64),
        ("length_count", ctypes.c_int64),
        ("avg_valid", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
        ("avg_value", ctypes.c_double),
    ]


def bind(library):
    library.tqex_batch_create.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.POINTER(BatchState)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_batch_create.restype = ctypes.c_int32
    library.tqex_batch_add_column.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_batch_add_column.restype = ctypes.c_int32
    library.tqex_batch_add_string_column.argtypes = [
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
    library.tqex_batch_add_string_column.restype = ctypes.c_int32
    library.tqex_batch_attach_dictionary_domain.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(DictionaryDomain),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_batch_attach_dictionary_domain.restype = ctypes.c_int32
    library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]
    library.tqex_dense_dictionary_grouped_window_export_batch.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_int32,
        ctypes.POINTER(DictionaryDomain),
        ctypes.c_int32,
        ctypes.POINTER(DictionaryDomain),
        ctypes.c_int32,
        ctypes.POINTER(WindowSpec),
        ctypes.POINTER(WindowRow),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_dense_dictionary_grouped_window_export_batch.restype = (
        ctypes.c_int32
    )


def check(status, error):
    if status != 0:
        raise RuntimeError(error.value.decode(errors="replace"))


def add_fixed(library, batch, values, scalar_type, error):
    slot = ctypes.c_int32(-1)
    check(
        library.tqex_batch_add_column(
            batch,
            values.ctypes.data_as(ctypes.c_void_p),
            scalar_type,
            None,
            ctypes.byref(slot),
            error,
            len(error),
        ),
        error,
    )
    return slot.value


def create_resident_batch(library, derived, source, lengths, device_index):
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    batch = ctypes.POINTER(BatchState)()
    check(
        library.tqex_batch_create(
            len(derived), device_index, ctypes.byref(batch), error, len(error)
        ),
        error,
    )
    try:
        derived_slot = add_fixed(library, batch, derived, 1, error)
        offsets = np.zeros(len(source) + 1, dtype=np.int64)
        source_slot = ctypes.c_int32(-1)
        check(
            library.tqex_batch_add_string_column(
                batch,
                offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                None,
                0,
                None,
                None,
                ctypes.byref(source_slot),
                error,
                len(error),
            ),
            error,
        )
        source_domain = DictionaryDomain(202, int(source.max()) + 1, EXACT_LEX)
        check(
            library.tqex_batch_attach_dictionary_domain(
                batch,
                source_slot.value,
                source.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(source),
                ctypes.byref(source_domain),
                error,
                len(error),
            ),
            error,
        )
        length_slot = add_fixed(library, batch, lengths, 2, error)
        return batch, (derived_slot, source_slot.value, length_slot), source_domain
    except Exception:
        library.tqex_batch_destroy(batch)
        raise


def generic_tensor_flow(
    derived, source, lengths, source_cardinality, threshold, limit, offset
):
    # Generic group-key encoder: discover values and materialize dense ids.
    keys, group_ids = torch.unique(derived, sorted=True, return_inverse=True)
    group_count = keys.numel()
    counts = torch.bincount(group_ids, minlength=group_count)

    # Generic COUNT/AVG update and dictionary-code MIN state.
    sums = torch.zeros(group_count, dtype=torch.int64, device=derived.device)
    sums.index_add_(0, group_ids, lengths)
    avg_counts = torch.bincount(group_ids, minlength=group_count)
    min_codes = torch.full(
        (group_count,),
        source_cardinality,
        dtype=torch.int64,
        device=derived.device,
    )
    min_codes.scatter_reduce_(0, group_ids, source.to(torch.int64), "amin")

    qualifying = torch.nonzero(counts > threshold).reshape(-1)
    averages = sums[qualifying].to(torch.float64) / avg_counts[qualifying]
    order = torch.argsort(averages, stable=True, descending=True)
    selected = qualifying[order][offset : offset + limit]
    packed = torch.stack(
        [keys[selected].to(torch.int64), min_codes[selected], counts[selected], sums[selected]],
        dim=0,
    )
    return packed.cpu()


def run_native(
    library,
    batch,
    slots,
    derived_domain,
    source_domain,
    spec,
    capacity,
):
    rows = (WindowRow * capacity)()
    written = ctypes.c_int64(-1)
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    check(
        library.tqex_dense_dictionary_grouped_window_export_batch(
            batch,
            slots[0],
            ctypes.byref(derived_domain),
            slots[1],
            ctypes.byref(source_domain),
            slots[2],
            ctypes.byref(spec),
            rows,
            capacity,
            ctypes.byref(written),
            error,
            len(error),
        ),
        error,
    )
    return [
        (
            rows[index].derived_code,
            rows[index].source_min_code,
            rows[index].count,
            rows[index].length_sum,
        )
        for index in range(written.value)
    ]


def paired_medians(native_call, generic_call, warmups, iterations):
    for _ in range(warmups):
        native_call()
        generic_call()
    native_samples = []
    generic_samples = []
    for iteration in range(iterations):
        calls = (
            ((native_call, native_samples), (generic_call, generic_samples))
            if iteration % 2 == 0
            else ((generic_call, generic_samples), (native_call, native_samples))
        )
        for callable_, samples in calls:
            start = time.perf_counter()
            callable_()
            samples.append((time.perf_counter() - start) * 1000.0)
    return (
        statistics.median(native_samples),
        native_samples,
        statistics.median(generic_samples),
        generic_samples,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--groups", type=int, default=128)
    parser.add_argument("--source-cardinality", type=int, default=2048)
    parser.add_argument("--threshold", type=int, default=100_000)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=7)
    args = parser.parse_args()
    if args.rows <= 0 or args.rows > 2_097_152:
        parser.error("--rows must be in [1, 2097152]")
    if args.groups < 4 or args.groups > args.rows:
        parser.error("--groups must be in [4, rows]")
    if args.source_cardinality <= 0:
        parser.error("--source-cardinality must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    row_ids = np.arange(args.rows, dtype=np.int64)
    derived = np.remainder(row_ids, args.groups).astype(np.int32)
    hot_rows = min(args.rows, 600_000)
    derived[:hot_rows] = np.remainder(row_ids[:hot_rows], 4).astype(np.int32)
    source = np.remainder(row_ids * 17 + 3, args.source_cardinality).astype(
        np.int32
    )
    lengths = (16 + np.remainder(source, 180)).astype(np.int64)
    derived_domain = DictionaryDomain(101, args.groups, EXACT_LEX)
    spec = WindowSpec(
        args.rows,
        int(lengths.max()),
        args.threshold,
        args.limit,
        args.offset,
        1,
        0,
        1,
    )

    library = ctypes.CDLL(str(args.library))
    bind(library)
    device_index = -1 if args.device == "cpu" else 0
    batch, slots, source_domain = create_resident_batch(
        library, derived, source, lengths, device_index
    )
    torch_device = torch.device("cpu" if device_index == -1 else "cuda:0")
    tensor_derived = torch.from_numpy(derived).to(torch_device)
    tensor_source = torch.from_numpy(source).to(torch_device)
    tensor_lengths = torch.from_numpy(lengths).to(torch_device)
    try:
        native_rows = run_native(
            library,
            batch,
            slots,
            derived_domain,
            source_domain,
            spec,
            args.limit,
        )
        generic_rows = generic_tensor_flow(
            tensor_derived,
            tensor_source,
            tensor_lengths,
            source_domain.cardinality,
            args.threshold,
            args.limit,
            args.offset,
        )
        generic_tuples = [
            tuple(int(generic_rows[field, row]) for field in range(4))
            for row in range(generic_rows.shape[1])
        ]
        if native_rows != generic_tuples:
            raise RuntimeError(
                f"result mismatch native={native_rows} generic={generic_tuples}"
            )
        native_call = lambda: run_native(
            library,
            batch,
            slots,
            derived_domain,
            source_domain,
            spec,
            args.limit,
        )
        generic_call = lambda: generic_tensor_flow(
            tensor_derived,
            tensor_source,
            tensor_lengths,
            source_domain.cardinality,
            args.threshold,
            args.limit,
            args.offset,
        )
        native_ms, native_samples, generic_ms, generic_samples = paired_medians(
            native_call,
            generic_call,
            args.warmups,
            args.iterations,
        )
        print(
            json.dumps(
                {
                    "rows": args.rows,
                    "device": args.device,
                    "groups": args.groups,
                    "source_cardinality": args.source_cardinality,
                    "threshold": args.threshold,
                    "limit": args.limit,
                    "offset": args.offset,
                    "native_median_ms": native_ms,
                    "generic_median_ms": generic_ms,
                    "speedup_vs_generic": generic_ms / native_ms,
                    "native_samples_ms": native_samples,
                    "generic_samples_ms": generic_samples,
                    "result_rows": len(native_rows),
                    "result_equal": True,
                    "resident_input": True,
                    "string_decode_included": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
    finally:
        library.tqex_batch_destroy(batch)


if __name__ == "__main__":
    main()
