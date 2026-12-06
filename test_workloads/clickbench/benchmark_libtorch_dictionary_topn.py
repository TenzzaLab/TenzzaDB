#!/usr/bin/env python3
"""A/B resident raw VARCHAR and authoritative dictionary ROW_TOP_N.

The dictionary, raw batches, dictionary-attached batches, and selection masks
are prepared before timing. Each sample measures state creation, two resident
morsel updates, final selected-window decode/export, and state destruction.
"""

import argparse
import ctypes
import json
import statistics
import time

import torch

from test_libtorch_sort_c_api import (
    ERROR_CAPACITY,
    FilterClause,
    ResidentSortKeySpec,
    RowTopNColumnSpec,
    RowTopNOutputColumn,
    SortCApiTests,
)


def synchronize(device_index):
    if device_index >= 0:
        torch.cuda.synchronize(device_index)


def make_batches(harness, phrases, event_times, dictionary, device_index):
    row_count = len(phrases)
    split = row_count // 2
    raw_batches = []
    dictionary_batches = []
    threshold = ctypes.c_int64(0)
    filter_state = harness.create_filter_state(
        [
            FilterClause(
                1,
                0,
                5,
                2,
                ctypes.cast(ctypes.pointer(threshold), ctypes.c_void_p),
                None,
                0,
                -1,
                -1,
            )
        ],
        device_index=device_index,
    )
    try:
        for start, end in ((0, split), (split, row_count)):
            count = end - start
            for attach, destination in (
                (False, raw_batches),
                (True, dictionary_batches),
            ):
                batch = harness.create_batch(count, device_index)
                times = (ctypes.c_int64 * count)(*event_times[start:end])
                row_ids = (ctypes.c_int64 * count)(*range(start, end))
                flags = (ctypes.c_int64 * count)(
                    *[int(phrase != b"") for phrase in phrases[start:end]]
                )
                assert harness.add_column(batch, times, 2) == 0
                assert harness.add_string_column(batch, phrases[start:end]) == 1
                assert harness.add_column(batch, row_ids, 2) == 2
                flag_slot = harness.add_column(batch, flags, 2)
                if attach:
                    harness.attach_string_dictionary(
                        dictionary, batch, 2, 1
                    )
                harness.apply_filter(filter_state, batch, [flag_slot])
                destination.append(batch)
    except Exception:
        for batch in raw_batches + dictionary_batches:
            harness.library.tqex_batch_destroy(batch)
        raise
    finally:
        harness.library.tqex_filter_state_destroy(filter_state)
    return raw_batches, dictionary_batches


def run_topn(
    harness, batches, dictionary, device_index, query_id, max_input_rows
):
    if query_id == 26:
        keys = (ResidentSortKeySpec * 1)(ResidentSortKeySpec(1, 5, 0, 0))
    else:
        keys = (ResidentSortKeySpec * 2)(
            ResidentSortKeySpec(0, 2, 0, 0),
            ResidentSortKeySpec(1, 5, 0, 0),
        )
    payload = RowTopNColumnSpec(1, 5)
    state = ctypes.c_void_p()
    error = ctypes.create_string_buffer(ERROR_CAPACITY)
    status = harness.library.tqex_row_topn_state_create(
        keys,
        len(keys),
        ctypes.byref(payload),
        1,
        10,
        0,
        max(1, max_input_rows),
        8 << 20,
        device_index,
        ctypes.byref(state),
        error,
        len(error),
    )
    if status != 0:
        raise RuntimeError(error.value.decode())
    try:
        if dictionary:
            harness.bind_row_topn_dictionary(state, 1, dictionary)
        for batch in batches:
            status = harness.library.tqex_row_topn_state_update(
                state, batch, error, len(error)
            )
            if status != 0:
                raise RuntimeError(error.value.decode())
        sizing = RowTopNOutputColumn(
            5, None, 0, None, 0, None, 0, None, 0, 0
        )
        row_count = ctypes.c_int64(-1)
        status = harness.library.tqex_row_topn_state_finalize(
            state,
            ctypes.byref(sizing),
            1,
            ctypes.byref(row_count),
            error,
            len(error),
        )
        if status != 0:
            raise RuntimeError(error.value.decode())
        offsets = (ctypes.c_int64 * (row_count.value + 1))()
        packed = (ctypes.c_uint8 * sizing.required_string_bytes)()
        validity = (ctypes.c_uint8 * row_count.value)()
        output = RowTopNOutputColumn(
            5,
            None,
            0,
            offsets,
            row_count.value + 1,
            packed,
            len(packed),
            validity,
            row_count.value,
            0,
        )
        status = harness.library.tqex_row_topn_state_finalize(
            state,
            ctypes.byref(output),
            1,
            ctypes.byref(row_count),
            error,
            len(error),
        )
        if status != 0:
            raise RuntimeError(error.value.decode())
        data = bytes(packed)
        return tuple(
            None
            if not validity[index]
            else data[offsets[index] : offsets[index + 1]]
            for index in range(row_count.value)
        )
    finally:
        harness.library.tqex_row_topn_state_destroy(state)


def sample(
    harness, raw_batches, dictionary_batches, dictionary, device_index,
    query_id, dictionary_first, max_input_rows,
):
    def timed(batches, decoder):
        synchronize(device_index)
        start = time.perf_counter_ns()
        result = run_topn(
            harness, batches, decoder, device_index, query_id,
            max_input_rows,
        )
        synchronize(device_index)
        return result, (time.perf_counter_ns() - start) / 1_000_000

    if dictionary_first:
        dictionary_result, dictionary_ms = timed(
            dictionary_batches, dictionary
        )
        raw_result, raw_ms = timed(raw_batches, None)
    else:
        raw_result, raw_ms = timed(raw_batches, None)
        dictionary_result, dictionary_ms = timed(
            dictionary_batches, dictionary
        )
    if raw_result != dictionary_result:
        raise AssertionError(
            f"Q{query_id} raw/dictionary selected windows differ"
        )
    return raw_ms, dictionary_ms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--categories", type=int, default=4096)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=7)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.rows < 2 or args.categories < 1:
        parser.error("rows must be >=2 and categories must be positive")
    device_index = 0 if args.device == "cuda" else -1
    if device_index == 0 and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    rows_per_morsel = (args.rows + 1) // 2
    phrases = [
        b"" if index % 97 == 0 else f"phrase-{index % args.categories:05d}".encode()
        for index in range(args.rows)
    ]
    event_times = [index % 100_003 for index in range(args.rows)]
    SortCApiTests.setUpClass()
    harness = SortCApiTests(methodName="test_version_and_cpu_backend")
    dictionary = harness.build_string_dictionary(phrases, device_index)
    raw_batches, dictionary_batches = make_batches(
        harness, phrases, event_times, dictionary, device_index
    )
    try:
        report = {
            "device": args.device,
            "rows": args.rows,
            "categories": args.categories,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "queries": {},
        }
        for query_id in (26, 27):
            for iteration in range(args.warmups):
                sample(
                    harness, raw_batches, dictionary_batches,
                    dictionary, device_index, query_id,
                    dictionary_first=bool(iteration % 2),
                    max_input_rows=rows_per_morsel,
                )
            raw_samples = []
            dictionary_samples = []
            for iteration in range(args.repetitions):
                raw_ms, dictionary_ms = sample(
                    harness, raw_batches, dictionary_batches,
                    dictionary, device_index, query_id,
                    dictionary_first=bool(
                        (args.warmups + iteration) % 2
                    ),
                    max_input_rows=rows_per_morsel,
                )
                raw_samples.append(raw_ms)
                dictionary_samples.append(dictionary_ms)
            raw_median = statistics.median(raw_samples)
            dictionary_median = statistics.median(dictionary_samples)
            report["queries"][f"Q{query_id}"] = {
                "raw_median_ms": raw_median,
                "dictionary_median_ms": dictionary_median,
                "speedup": raw_median / dictionary_median,
                "qualified": dictionary_median < raw_median,
                "raw_samples_ms": raw_samples,
                "dictionary_samples_ms": dictionary_samples,
            }
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if all(
            result["qualified"] for result in report["queries"].values()
        ) else 2
    finally:
        for batch in raw_batches + dictionary_batches:
            harness.library.tqex_batch_destroy(batch)
        harness.library.tqex_string_dictionary_state_destroy(dictionary)


if __name__ == "__main__":
    raise SystemExit(main())
