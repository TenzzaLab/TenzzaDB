#!/usr/bin/env python3
"""A/B the Q43 minute-count fusion against the existing native stages."""

import argparse
import ctypes
import json
import statistics
import time
from array import array
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = PROJECT_ROOT / "native" / "build" / "libtqex_libtorch.so"
ERROR_CAPACITY = 256
MICROS_PER_MINUTE = 60_000_000


class ExpressionInstruction(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_int32),
        ("result_type", ctypes.c_int32),
        ("input_index", ctypes.c_int32),
        ("is_null", ctypes.c_int32),
        ("int64_value", ctypes.c_int64),
        ("double_value", ctypes.c_double),
    ]


class ExpressionOutputSpec(ctypes.Structure):
    _fields_ = [
        ("instruction_offset", ctypes.c_int64),
        ("instruction_count", ctypes.c_int64),
        ("result_type", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class TemporalOrderSpec(ctypes.Structure):
    _fields_ = [
        ("descending", ctypes.c_int32),
        ("nulls_first", ctypes.c_int32),
    ]


class BatchState(ctypes.Structure):
    pass


class ExpressionProgram(ctypes.Structure):
    pass


class UniqueCountResult(ctypes.Structure):
    pass


def _configure(library):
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
    library.tqex_batch_intersect_selection_bool_slot.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_batch_intersect_selection_bool_slot.restype = ctypes.c_int32
    library.tqex_batch_destroy.argtypes = [ctypes.POINTER(BatchState)]

    library.tqex_temporal_count_once_export_minute_ordered_window.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_int32,
        ctypes.POINTER(TemporalOrderSpec),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_temporal_count_once_export_minute_ordered_window.restype = (
        ctypes.c_int32
    )

    library.tqex_expression_program_create.argtypes = [
        ctypes.POINTER(ExpressionInstruction),
        ctypes.c_int64,
        ctypes.POINTER(ExpressionOutputSpec),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.POINTER(ExpressionProgram)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_expression_program_create.restype = ctypes.c_int32
    library.tqex_expression_program_evaluate_batch.argtypes = [
        ctypes.POINTER(ExpressionProgram),
        ctypes.POINTER(BatchState),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_expression_program_evaluate_batch.restype = ctypes.c_int32
    library.tqex_expression_program_destroy.argtypes = [
        ctypes.POINTER(ExpressionProgram)
    ]

    library.tqex_group_key_unique_count_create_batch.argtypes = [
        ctypes.POINTER(BatchState),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.POINTER(UniqueCountResult)),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_group_key_unique_count_create_batch.restype = ctypes.c_int32
    library.tqex_group_key_unique_count_export.argtypes = [
        ctypes.POINTER(UniqueCountResult),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    library.tqex_group_key_unique_count_export.restype = ctypes.c_int32
    library.tqex_group_key_unique_count_destroy.argtypes = [
        ctypes.POINTER(UniqueCountResult)
    ]


def _check(status, error, operation):
    if status != 0:
        detail = error.value.decode(errors="replace")
        raise RuntimeError(f"{operation} failed: {detail}")


class Benchmark:
    def __init__(self, library, row_count, device_index, limit, offset):
        self.library = library
        self.row_count = row_count
        self.device_index = device_index
        self.limit = limit
        self.offset = offset
        self._keepalive = []
        self.batch, self.timestamp_slot = self._create_q43_like_batch()
        self.program = self._create_expression_program()

    def close(self):
        self.library.tqex_expression_program_destroy(self.program)
        self.library.tqex_batch_destroy(self.batch)

    def _create_q43_like_batch(self):
        # 48 hours provide 2,880 minute groups. The coprime selection stride
        # models Q43's predicates while retaining every minute for OFFSET 1000.
        values = array(
            "q",
            (
                (index % 2880) * MICROS_PER_MINUTE
                + (index % 60) * 1_000_000
                for index in range(self.row_count)
            ),
        )
        selection = array(
            "B", (1 if index % 17 == 0 else 0 for index in range(self.row_count))
        )
        self._keepalive.extend([values, selection])
        batch = ctypes.POINTER(BatchState)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        _check(
            self.library.tqex_batch_create(
                self.row_count,
                self.device_index,
                ctypes.byref(batch),
                error,
                len(error),
            ),
            error,
            "batch create",
        )
        try:
            timestamp_slot = ctypes.c_int32(-1)
            values_view = (ctypes.c_int64 * self.row_count).from_buffer(values)
            _check(
                self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(values_view, ctypes.c_void_p),
                    2,
                    None,
                    ctypes.byref(timestamp_slot),
                    error,
                    len(error),
                ),
                error,
                "timestamp upload",
            )
            selection_slot = ctypes.c_int32(-1)
            selection_view = (ctypes.c_uint8 * self.row_count).from_buffer(selection)
            _check(
                self.library.tqex_batch_add_column(
                    batch,
                    ctypes.cast(selection_view, ctypes.c_void_p),
                    5,
                    None,
                    ctypes.byref(selection_slot),
                    error,
                    len(error),
                ),
                error,
                "selection upload",
            )
            _check(
                self.library.tqex_batch_intersect_selection_bool_slot(
                    batch, selection_slot.value, error, len(error)
                ),
                error,
                "selection intersection",
            )
            return batch, timestamp_slot.value
        except Exception:
            self.library.tqex_batch_destroy(batch)
            raise

    def _create_expression_program(self):
        instructions = (ExpressionInstruction * 2)(
            ExpressionInstruction(1, 7, 0, 0, 0, 0.0),
            ExpressionInstruction(19, 7, 0, 0, 0, 0.0),
        )
        outputs = (ExpressionOutputSpec * 1)(
            ExpressionOutputSpec(0, 2, 7, 0)
        )
        program = ctypes.POINTER(ExpressionProgram)()
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        _check(
            self.library.tqex_expression_program_create(
                instructions,
                len(instructions),
                outputs,
                len(outputs),
                ctypes.byref(program),
                error,
                len(error),
            ),
            error,
            "expression program create",
        )
        return program

    def fused(self):
        buckets = (ctypes.c_int64 * self.limit)()
        validity = (ctypes.c_uint8 * self.limit)()
        counts = (ctypes.c_int64 * self.limit)()
        written = ctypes.c_int64(-1)
        spec = TemporalOrderSpec(0, 0)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        _check(
            self.library.tqex_temporal_count_once_export_minute_ordered_window(
                self.batch,
                self.timestamp_slot,
                ctypes.byref(spec),
                self.limit,
                self.offset,
                buckets,
                validity,
                counts,
                self.limit,
                ctypes.byref(written),
                error,
                len(error),
            ),
            error,
            "fused temporal count",
        )
        return [
            (buckets[index] if validity[index] else None, counts[index])
            for index in range(written.value)
        ]

    def staged(self):
        input_slots = (ctypes.c_int32 * 1)(self.timestamp_slot)
        output_slots = (ctypes.c_int32 * 1)(-1)
        error = ctypes.create_string_buffer(ERROR_CAPACITY)
        _check(
            self.library.tqex_expression_program_evaluate_batch(
                self.program,
                self.batch,
                input_slots,
                len(input_slots),
                output_slots,
                len(output_slots),
                error,
                len(error),
            ),
            error,
            "date_trunc expression",
        )
        grouped = ctypes.POINTER(UniqueCountResult)()
        _check(
            self.library.tqex_group_key_unique_count_create_batch(
                self.batch,
                output_slots[0],
                ctypes.byref(grouped),
                error,
                len(error),
            ),
            error,
            "unique-count group encode",
        )
        try:
            buckets = (ctypes.c_int64 * self.limit)()
            counts = (ctypes.c_int64 * self.limit)()
            written = ctypes.c_int64(-1)
            _check(
                self.library.tqex_group_key_unique_count_export(
                    grouped,
                    self.offset,
                    buckets,
                    counts,
                    self.limit,
                    ctypes.byref(written),
                    error,
                    len(error),
                ),
                error,
                "ordered key window export",
            )
            return [
                (buckets[index], counts[index])
                for index in range(written.value)
            ]
        finally:
            self.library.tqex_group_key_unique_count_destroy(grouped)


def _measure(operation, warmups, iterations):
    for _ in range(warmups):
        operation()
    samples = []
    result = None
    for _ in range(iterations):
        started = time.perf_counter_ns()
        result = operation()
        samples.append((time.perf_counter_ns() - started) / 1_000_000)
    return result, samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=9)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--offset", type=int, default=1000)
    args = parser.parse_args()

    library = ctypes.CDLL(str(args.library))
    _configure(library)
    benchmark = Benchmark(
        library,
        args.rows,
        0 if args.device == "cuda" else -1,
        args.limit,
        args.offset,
    )
    try:
        staged_result, staged_ms = _measure(
            benchmark.staged, args.warmups, args.iterations
        )
        fused_result, fused_ms = _measure(
            benchmark.fused, args.warmups, args.iterations
        )
        if fused_result != staged_result:
            raise AssertionError(
                f"fused/staged mismatch: {fused_result!r} != {staged_result!r}"
            )
        staged_median = statistics.median(staged_ms)
        fused_median = statistics.median(fused_ms)
        print(
            json.dumps(
                {
                    "device": args.device,
                    "rows": args.rows,
                    "selected_stride": 17,
                    "groups": 2880,
                    "limit": args.limit,
                    "offset": args.offset,
                    "warmups": args.warmups,
                    "iterations": args.iterations,
                    "staged_median_ms": staged_median,
                    "fused_median_ms": fused_median,
                    "speedup": staged_median / fused_median,
                    "exact": True,
                    "staged_samples_ms": staged_ms,
                    "fused_samples_ms": fused_ms,
                },
                indent=2,
            )
        )
    finally:
        benchmark.close()


if __name__ == "__main__":
    main()
